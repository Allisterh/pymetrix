"""Reference plugin: machine-learning classifiers for a binary or categorical outcome, backed by scikit-learn.

    fit = Equation("recession ~ spread[-1] + pmi[-1] + dlog(ip)[-1]").fit(data, method=RandomForestClassifier())
    fit.summary()                      # log loss, Brier score, ROC area and accuracy: cross-validated and in sample
    fit.probabilities()                # P(each class), period by period; fit.predict() is P(the second class) when binary
    fit.confusion(threshold=0.3)       # signals against outcomes on the cross-validation's later periods
    fit.roc()                          # the ROC curve and its area, on the same periods

A classifier is a method of an equation, as the regression learners are, with its own class: ``DecisionTreeClassifier``,
``RandomForestClassifier``, ``ExtraTreesClassifier``, ``GradientBoostingClassifier``, ``NearestNeighboursClassifier``
and ``SupportVectorClassifier`` here, ``XGBoostClassifier`` and ``LightGBMClassifier`` in ``pymetrix.ext.boosting``.
The outcome is the equation's left-hand side: 0/1, a few whole numbers, true/false, or text (each distinct value a
class, named as in the data). The classes are sorted; with two, the second (1, True, or the later name) is the
event whose probability ``predict()`` gives.

Each is judged as the regression learners are, by expanding-window cross-validation: the sample is split in
``folds`` windows, each fitted on the periods before it and scored on its own later periods, so every score is of a
probability made without the outcome it predicts. A window whose training periods hold a single class is not scored
(the summary says so). The in-sample scores, which flatter flexible learners, are shown beside them and labelled.
Returns a ``FittedClassifier``. Install with ``pip install "pymetrix[ml]"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
import pandas as pd

from ..adapters import require
from ..adapters import sklearn as specs
from ..adapters.base import AdapterSpec, BackendOptions, check_backend_options, with_backend
from ..errors import NotSupportedError, SpecificationError
from ..forms import Widget
from ..output import Table
from ..plugins import register
from ..results import BackendResult
from .sklearn import _FOLDS, PLUGIN, FittedLearner, _changed, _scaled, time_series_folds, tree_table
from .._maturity import maturity
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset
    from ..estimation.equation import Equation

__all__ = ["DecisionTreeClassifier", "ExtraTreesClassifier", "FittedClassifier", "GradientBoostingClassifier", "NearestNeighboursClassifier",
           "RandomForestClassifier", "SupportVectorClassifier", "classification_scores"]

MAX_CLASSES = 20  # more distinct whole numbers than this is a count or a measurement, not a set of classes
_SEED = Widget("number", min=0, max=2**31 - 1, advanced=True, help="seed of the random draws: the same seed gives the same fit")
_BALANCED = Widget("checkbox", advanced=True, help="weight each class inversely to its frequency, so a rare event counts as much as the rest")
_OPTIONS = Widget("", advanced=True, help="other scikit-learn arguments of the estimator")
_TOPICS = ("machine-learning-classifiers", "learner-tuning")


# ---------------------------------------------------------------------------------------------
# scores


@maturity("beta")
@positional()
def classification_scores(proba: Any, outcome: Any, threshold: float = 0.5) -> dict[str, float]:
    """Log loss, Brier score, ROC area (AUC) and accuracy of class probabilities ``proba`` (n by K, columns in class
    order) for ``outcome`` (class codes 0 .. K-1). Log loss: -mean log p(observed class), probabilities clipped to
    [eps, 1 - eps]. Brier score: with two classes the mean squared gap between P(second class) and the 0/1 outcome;
    with more, the sum over classes of the squared gaps, averaged over observations (Brier 1950). AUC: with two
    classes the Mann-Whitney area of P(second class); with more, the mean of each class's one-against-the-rest area
    (over the classes both present and absent among the outcomes). Accuracy: with two classes the share right when
    P(second class) at or above ``threshold`` predicts it; with more, the most probable class."""
    from ..stats.signals import _auc

    P = np.asarray(proba, float)
    y = np.asarray(outcome, int)
    n, K = P.shape
    if n == 0:
        return {"log_loss": float("nan"), "brier": float("nan"), "auc": float("nan"), "accuracy": float("nan")}
    eps = np.finfo(float).eps
    log_loss = float(-np.mean(np.log(np.clip(P[np.arange(n), y], eps, 1 - eps))))
    onehot = np.eye(K)[y]
    if K == 2:
        brier = float(np.mean((P[:, 1] - onehot[:, 1]) ** 2))
        auc = _auc(P[:, 1], onehot[:, 1]) if 0 < onehot[:, 1].sum() < n else float("nan")
        accuracy = float(np.mean((P[:, 1] >= threshold) == (y == 1)))
    else:
        brier = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
        areas = [_auc(P[:, k], onehot[:, k]) for k in range(K) if 0 < onehot[:, k].sum() < n]
        auc = float(np.mean(areas)) if areas else float("nan")
        accuracy = float(np.mean(np.argmax(P, axis=1) == y))
    return {"log_loss": log_loss, "brier": brier, "auc": auc, "accuracy": accuracy}


# ---------------------------------------------------------------------------------------------
# the fitted classifier


def _label(value: Any) -> str:
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


@dataclass(frozen=True, eq=False)
class FittedClassifier(BackendResult):
    """A machine-learning classifier of an equation's outcome on its regressors: class probabilities in sample and from
    expanding-window cross-validation, their scores (log loss, Brier score, ROC area, accuracy), confusion tables and
    ROC curves, the importance of each regressor, and probabilities for new periods."""

    equation: Any
    method: Any
    model: Any = field(repr=False)
    names: list[str] = field(default_factory=list)  # the regressors, as in the equation
    classes: tuple[str, ...] = ()  # the outcome's classes, sorted, named as in the data
    y: pd.Series = field(repr=False, default_factory=pd.Series)  # the outcome as class codes 0 .. K-1
    X: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)
    cv_proba: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)  # probabilities of the windows' later periods, by class
    skipped: tuple[str, ...] = ()  # cross-validation windows not scored: their training periods held one class
    provenance: Any = None

    needs_backend: ClassVar[bool] = True  # probabilities call the fitted estimator: kept when pickled; projects recompute it
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = ()

    @property
    def backend_result(self) -> Any:
        """The library's own result object (``model``)."""
        return self.model

    @property
    def dependent(self) -> str:
        return self.equation.require_dependent()

    @property
    def binary(self) -> bool:
        return len(self.classes) == 2

    @property
    def positive(self) -> str:
        """The event of a binary outcome: the second class (1 of 0/1, True of False, the later name)."""
        if not self.binary:
            raise NotSupportedError(f"{self.dependent} has {len(self.classes)} classes: name one (cls=...) of {', '.join(self.classes)}")
        return self.classes[1]

    @property
    def outcome(self) -> pd.Series:
        """The outcome with its class names."""
        return pd.Series(pd.Categorical.from_codes(self.y.to_numpy(int), list(self.classes)), index=self.y.index, name=self.dependent)

    def _columns(self) -> list[str]:
        return [f"P({c})" for c in self.classes]

    def _proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X), float)

    def probabilities(self, data: Dataset | None = None, span: Any = None) -> pd.DataFrame:
        """Each class's probability, period by period: in the fit's sample (``data`` empty; ``span`` a part of it), or
        over ``span`` of ``data`` from its regressors as observed (periods with one missing are left blank)."""
        if data is None:
            X = self.X if span is None else self.X.loc[span[0]:span[1]]
            return pd.DataFrame(self._proba(X.to_numpy(float)), index=X.index, columns=self._columns())
        mask = np.asarray(data.sample_mask(span))
        X = FittedLearner._features(self, data).loc[data.frame.index[mask]]  # type: ignore[arg-type]
        ok = X.notna().all(axis=1)
        out = pd.DataFrame(np.nan, index=X.index, columns=self._columns())
        if ok.any():
            out.loc[ok] = self._proba(X[ok].to_numpy(float))
        return out

    def predict(self, data: Dataset | None = None, span: Any = None) -> Any:
        """The probability of the event (binary: the second class) as a series; with more classes, every class's."""
        P = self.probabilities(data, span)
        return P[f"P({self.positive})"] if self.binary else P

    def classify(self, data: Dataset | None = None, span: Any = None, threshold: float = 0.5) -> pd.Series:
        """The predicted class, period by period: binary, the event when its probability is at or above ``threshold``;
        otherwise the most probable class."""
        P = self.probabilities(data, span)
        ok = P.notna().all(axis=1).to_numpy()
        codes = np.where(P.iloc[:, 1].to_numpy() >= threshold, 1, 0) if self.binary else np.argmax(P.fillna(0).to_numpy(), axis=1)
        labels = np.array(self.classes, dtype=object)[codes]
        return pd.Series(np.where(ok, labels, None), index=P.index, name=f"{self.dependent} (predicted)")

    @property
    def fitted(self) -> pd.Series:
        """In-sample P(event) of a binary outcome (``probabilities()`` for every class)."""
        if not self.binary:
            raise NotSupportedError(f"a FittedClassifier of {len(self.classes)} classes has no single fitted series; use .probabilities()")
        return self.predict().rename("fitted")

    @property
    def resid(self) -> pd.Series:
        """In-sample 1(event) - P(event) of a binary outcome."""
        if not self.binary:
            raise NotSupportedError(f"a FittedClassifier of {len(self.classes)} classes has no resid; use .probabilities()")
        return ((self.y == 1).astype(float) - self.fitted).rename("resid")

    def _pair(self, sample: str) -> tuple[np.ndarray, np.ndarray, pd.Index]:
        if sample in ("cv", "cross-validated"):
            return self.cv_proba.to_numpy(float), self.y.loc[self.cv_proba.index].to_numpy(int), self.cv_proba.index
        if sample in ("in-sample", "in_sample"):
            return self._proba(self.X.to_numpy(float)), self.y.to_numpy(int), self.y.index
        raise SpecificationError(f"sample is 'cv' (the cross-validation's later periods) or 'in-sample', not {sample!r}")

    def scores_of(self, sample: str = "cv", threshold: float = 0.5) -> dict[str, float]:
        """``classification_scores`` of the cross-validated (``"cv"``) or in-sample probabilities."""
        P, y, _ = self._pair(sample)
        return classification_scores(P, y, threshold=threshold)

    @property
    def stats(self) -> dict[str, float]:
        cv, ins = self.scores_of("cv"), self.scores_of("in-sample")
        return {"nobs": float(len(self.y)), "classes": float(len(self.classes)), "cv_nobs": float(len(self.cv_proba)),
                **{f"cv_{k}": v for k, v in cv.items()}, **ins}

    def scores(self, threshold: float = 0.5) -> Table:
        """The scores of the cross-validated probabilities beside the in-sample ones."""
        cv, ins = self.scores_of("cv", threshold), self.scores_of("in-sample", threshold)
        rule = f"P({self.positive}) at or above {threshold:g}" if self.binary else "the most probable class"
        labels = {"log_loss": "log loss", "brier": "Brier score", "auc": "ROC area (AUC)", "accuracy": f"accuracy ({rule})"}
        rows = [[len(self.cv_proba), len(self.y)]] + [[cv[k], ins[k]] for k in labels]
        return Table(["cross-validated", "in-sample"], rows, index=["observations", *labels.values()], index_name="score",
                     title=f"{self.equation.text}: {self.method.label}", notes=self._notes())

    def _notes(self) -> tuple[str, ...]:
        counts = np.bincount(self.y.to_numpy(int), minlength=len(self.classes))
        classes = ", ".join(f"{c} ({k})" for c, k in zip(self.classes, counts))
        windows = f"Cross-validation: {self.method.folds} expanding windows, each scored on the periods after its training periods"
        if self.skipped:
            windows += f"; {len(self.skipped)} not scored, their training periods holding one class: {'; '.join(self.skipped)}"
        return (f"Classes of {self.dependent}: {classes}. Regressors: {', '.join(self.names)}. Sample {self.y.index[0]} to {self.y.index[-1]}.",
                windows + ". In-sample scores flatter flexible learners: judge them by the cross-validated ones.",
                "Log loss and the Brier score: lower is better; ROC area: 0.5 is no better than chance, 1 perfect.")

    def summary(self) -> Table:
        return self.scores()

    def confusion(self, threshold: float = 0.5, sample: str = "cv") -> Any:
        """Predicted against observed classes on the cross-validation's later periods (``sample="cv"``) or in sample:
        binary, a ``ClassificationTable`` of P(event) at ``threshold`` (hit rate, false alarms, precision, ...);
        otherwise a table of counts, the most probable class predicted."""
        P, y, index = self._pair(sample)
        if self.binary:
            from ..stats.signals import classification_table

            scores = pd.Series(P[:, 1], index=index, name=f"P({self.positive})")
            return classification_table(scores, pd.Series((y == 1).astype(float), index=index, name=f"{self.dependent} = {self.positive}"),
                                        threshold=threshold)
        K = len(self.classes)
        counts = np.zeros((K, K), int)
        np.add.at(counts, (y, np.argmax(P, axis=1)), 1)
        which = "cross-validated" if sample in ("cv", "cross-validated") else "in-sample"
        return Table([f"predicted {c}" for c in self.classes], counts.tolist(), index=list(self.classes), index_name="observed",
                     title=f"Confusion table ({which}): {self.equation.text}",
                     notes=(f"{len(y)} periods; the most probable class is predicted. Accuracy {np.trace(counts) / max(len(y), 1):.3f}.",))

    def roc(self, sample: str = "cv", cls: str | None = None, **options: Any) -> Any:
        """The ROC curve of P(``cls``) (binary: the event) against the outcome being ``cls``, and its area with DeLong's
        interval (``pymetrix.roc_analysis``; ``options`` go to it), on the cross-validation's later periods or in sample."""
        from ..stats.signals import roc_analysis

        cls = self.positive if cls is None else str(cls)
        if cls not in self.classes:
            raise SpecificationError(f"{cls!r} is not a class of {self.dependent}: {', '.join(self.classes)}")
        k = self.classes.index(cls)
        P, y, index = self._pair(sample)
        return roc_analysis(pd.Series(P[:, k], index=index, name=f"P({cls})"),
                            pd.Series((y == k).astype(float), index=index, name=f"{self.dependent} = {cls}"), **options)

    def importance(self, reps: int = 10, seed: int = 0) -> Table:
        """Permutation importance: how much the in-sample log loss rises when each regressor is shuffled."""
        inspection = require("sklearn.inspection")
        result = inspection.permutation_importance(self.model, self.X.to_numpy(float), self.y.to_numpy(int), n_repeats=int(reps),
                                                   random_state=seed, scoring="neg_log_loss")
        order = np.argsort(-result.importances_mean)
        rows = [[float(result.importances_mean[j]), float(result.importances_std[j])] for j in order]
        return Table(["rise in log loss", "sd"], rows, index=[self.names[j] for j in order], index_name="regressor",
                     title="Permutation importance", notes=(f"{reps} shuffles of each regressor; larger means the classifier relies on it more.",))

    def tree(self, max_depth: int | None = None) -> Table:
        """A decision tree's splits, top down (``DecisionTreeClassifier``): each branch with the observations reaching it
        and each class's share there."""
        return tree_table(self.model, self.names, list(self.classes), max_depth, title=f"{self.equation.text}: {self.method.label}")

    def plot(self) -> Any:
        from ..figures import Figure, Line, Panel

        if self.binary:
            event = (self.y == 1).astype(float).rename(f"{self.positive} (1) or not (0)")
            lines = (Line(event, event.name, color="#222222", step=True),
                     Line(self.cv_proba.iloc[:, 1], f"P({self.positive}), cross-validated"),
                     Line(self.predict(), f"P({self.positive}), in sample", style="--"))
        else:
            lines = tuple(Line(self.cv_proba[c], f"P({c}), cross-validated") for c in self.classes)
        return Figure((Panel(lines, title=f"{self.equation.text}: {self.method.label}"),))

    def __repr__(self) -> str:
        cv = self.scores_of("cv")
        return (f"<FittedClassifier {self.method.label}: {self.equation.text}, {len(self.y)} observations, {len(self.classes)} classes, "
                f"CV log loss {cv['log_loss']:.4g}>")


# ---------------------------------------------------------------------------------------------
# fitting


def _check(eq: Equation, method: str) -> None:
    from ..estimation.families import Gaussian, Logit, Multinomial, Probit

    if eq.form != "linear" or eq.fixed_effects:
        raise SpecificationError(f"{method} needs a linear-form equation without fe()")
    if not isinstance(eq.family, (Gaussian, Logit, Probit, Multinomial)) or eq.has_error_model:
        raise SpecificationError(f"{method} classifies the left-hand side: leave the family alone (no ARMA or GARCH terms)")


def _coded(eq: Equation, data: Dataset) -> tuple[Dataset, list[str] | None]:
    """The data with a non-numeric outcome (text, categories, true/false) as codes 0 .. K-1, and its classes' names;
    a numeric outcome is left as it is (None)."""
    from ..data import Dataset as _Dataset

    lhs = eq.lhs
    if type(lhs).__name__ != "Name" or lhs.id not in data.frame.columns:
        return data, None
    column = data.frame[lhs.id]
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        return data, None
    if isinstance(column.dtype, pd.CategoricalDtype):
        names = [str(c) for c in column.cat.categories]
        codes = column.cat.codes.astype(float).where(column.notna())
    else:
        present = column.dropna()
        names_raw = sorted(present.unique(), key=lambda v: (str(type(v)), v) if isinstance(v, (bool, np.bool_)) else (str(type(v)), str(v)))
        lookup = {v: k for k, v in enumerate(names_raw)}
        names = [str(v) for v in names_raw]
        codes = column.map(lambda v: lookup.get(v, np.nan) if pd.notna(v) else np.nan).astype(float)
    frame = data.frame.copy()
    frame[lhs.id] = codes
    return _Dataset(frame, data.axes, data.variables), names


def _design(eq: Equation, data: Dataset, span: Any, where: Any, weights: Any, missing: str,
            method: str) -> tuple[Any, list[int], np.ndarray, tuple[str, ...], Dataset]:
    from ..estimation.design import linear_design

    _check(eq, method)
    if weights:
        raise SpecificationError(f"{method} does not take weights (balanced weights the classes)")
    if data.kind != "time_series":
        raise SpecificationError(f"{method} validates on later periods, so it needs time-series data")
    coded, names = _coded(eq, data)
    d = linear_design(eq, coded, span, where, None, missing)
    regressors = [j for j, n in enumerate(d.names) if n != "const"]
    if not regressors:
        raise SpecificationError(f"{method} needs at least one regressor besides the constant")
    if any(d.names[j] not in [t.label for t in eq.terms] for j in regressors):
        raise SpecificationError(f"{method} takes numeric regressors (no categorical terms)")
    values = d.y
    present = np.unique(values)
    if names is None:
        if not np.all(np.isfinite(present)) or not np.all(present == np.round(present)) or len(present) > MAX_CLASSES:
            raise SpecificationError(f"{method} classifies an outcome with a few classes (0/1, a few whole numbers, true/false or text); "
                                     f"{eq.require_dependent()} has {len(present)} distinct values, not all whole: use a regression learner")
        classes = tuple(_label(v) for v in present)
    else:
        classes = tuple(names[int(v)] for v in present)
    if len(present) < 2:
        raise SpecificationError(f"{eq.require_dependent()} has a single class in the sample ({classes[0] if classes else 'none'}): nothing to classify")
    codes = np.searchsorted(present, values).astype(int)
    return d, regressors, codes, classes, coded


def _classify(method: Any, eq: Equation, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> FittedClassifier:
    from dataclasses import replace

    from ..estimation.design import provenance

    d, regressors, y, classes, coded = _design(eq, data, span, where, weights, missing, method.label)
    names = [d.names[j] for j in regressors]
    X = d.X[:, regressors]
    K = len(classes)
    parts, skipped = [], []
    adapter, plugin = getattr(method, "backend_adapter", specs.ADAPTER), getattr(method, "plugin_info", PLUGIN)
    with adapter.run(method.adapter_spec, method) as run:
        for k, (train, test) in enumerate(time_series_folds(len(y), method.folds), 1):
            present = np.unique(y[train])
            if len(present) < 2:  # nothing to learn: the window is not scored
                skipped.append(f"window {k} ({d.index[train[0]]} to {d.index[train[-1]]}, all {classes[present[0]]})")
                continue
            model = method._model(run)
            model.fit(X[train], np.searchsorted(present, y[train]))  # a window may lack a class: codes 0 .. m-1 of those it has
            P = np.zeros((len(test), K))
            P[:, present] = model.predict_proba(X[test])
            parts.append(pd.DataFrame(P, index=d.index[test], columns=list(classes)))
        if not parts:
            raise SpecificationError(f"every cross-validation window's training periods hold a single class of {eq.require_dependent()}: "
                                     "use fewer folds or a longer sample")
        model = method._model(run)
        model.fit(X, y)
    prov = with_backend(provenance(eq, method, coded, d.index, d.dropped), run.record, plugin=f"{plugin.name} {plugin.version}")
    prov = replace(prov, seed=getattr(method, "seed", None), resolved={"classes": list(classes)})
    return FittedClassifier(eq, method, model, names, classes, pd.Series(y, index=d.index, name=eq.require_dependent()),
                            pd.DataFrame(X, index=d.index, columns=names), pd.concat(parts), tuple(skipped), prov)


def _weighting(method: Any) -> dict[str, Any]:
    return {"class_weight": "balanced"} if method.balanced else {}


# ---------------------------------------------------------------------------------------------
# the classifiers


@positional()
@dataclass(frozen=True)
class DecisionTreeClassifier:
    """A single classification tree: the sample split again and again on one regressor at a time, each leaf giving its periods' class shares.

    One tree is the easiest classifier to read: ``fit.tree()`` lists its splits, each with the observations reaching
    it and the share of each class there, which is the probability the tree gives. It is also unstable: a small
    change in the sample can change the first split and everything below it, which is why forests average many
    trees. Keep it shallow (the deepest it grows, the fewest observations in a leaf) or prune it (cost-complexity
    pruning removes splits that improve the impurity by less than the penalty per leaf). Small leaves give
    probabilities of exactly 0 or 1, which the log loss punishes when wrong. Judge it by the cross-validated scores
    in the summary (expanding windows, each scored on later periods), not the in-sample ones.
    """

    maturity: ClassVar[str] = "beta"
    label: ClassVar[str] = "Decision tree classifier"
    kind: ClassVar[str] = "classifier"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    references: ClassVar[tuple[str, ...]] = (
        "Breiman, L., Friedman, J. H., Olshen, R. A. and Stone, C. J. (1984). Classification and Regression Trees. Wadsworth.",
    )
    requires: ClassVar[tuple[str, ...]] = ("sklearn",)
    wraps: ClassVar[str] = "sklearn.tree.DecisionTreeClassifier"
    adapter_spec: ClassVar[AdapterSpec] = specs.DECISION_TREE_CLASSIFIER

    max_depth: Annotated[int | None, Widget("number", min=1, max=100, help="the deepest the tree grows; empty = no limit")] = 4
    min_leaf: Annotated[int, Widget("number", min=1, max=500, help="the fewest observations in a leaf (larger: smoother probabilities)")] = 5
    pruning: Annotated[float, Widget("number", min=0, max=1e6, step=0.001,
                                     help="cost-complexity pruning (ccp_alpha): the fall in impurity a leaf must buy; 0 = none")] = 0.0
    folds: Annotated[int, _FOLDS] = 5
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True,
                                help="seed of the order regressors are tried in (it breaks ties between equal splits)")] = 0
    balanced: Annotated[bool, _BALANCED] = False
    min_split: Annotated[int, Widget("number", min=2, max=500, advanced=True, help="the fewest observations a node needs to be split")] = 2
    criterion: Annotated[Literal["gini", "entropy", "log_loss"], Widget(
        "choice", advanced=True, help="the impurity a split reduces: Gini, entropy (log loss is the same)")] = "gini"

    backend_options: Annotated[BackendOptions, _OPTIONS] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)

    def _model(self, run: Any) -> Any:
        more = _changed(self, {"pruning": ("ccp_alpha", 0.0), "min_split": ("min_samples_split", 2), "criterion": ("criterion", "gini")})
        return run.call("model", require("sklearn.tree").DecisionTreeClassifier, max_depth=None if self.max_depth is None else int(self.max_depth),
                        min_samples_leaf=int(self.min_leaf), random_state=int(self.seed), **_weighting(self), **more)

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedClassifier:
        return _classify(self, eq, data, span, where, weights, missing)


_FOREST_DOC = """

    Averaging many decorrelated trees smooths the probabilities and captures nonlinearities and interactions with
    little tuning: more trees only reduce noise, larger leaves and fewer regressors per split smooth the fit. Each
    tree's leaves give class shares, and the forest's probability is their average. With a rare event, balanced
    weights make it count as much as the rest (the probabilities are then no longer its frequency). Judge the fit by
    the cross-validated scores in the summary (expanding windows, each scored on later periods), not the in-sample
    ones, which a forest nearly always gets right. ``fit.importance()`` shows how much the probabilities rely on each
    regressor, not a causal effect.
    """


def _forest_model(method: Any, run: Any, cls: Any, bootstrap_default: bool) -> Any:
    more = _changed(method, {"max_depth": ("max_depth", None), "min_split": ("min_samples_split", 2), "criterion": ("criterion", "gini"),
                             "bootstrap": ("bootstrap", bootstrap_default), "max_samples": ("max_samples", None), "pruning": ("ccp_alpha", 0.0)})
    return run.call("model", cls, n_estimators=int(method.trees), min_samples_leaf=int(method.min_leaf), max_features=float(method.max_features),
                    random_state=int(method.seed), **_weighting(method), **more)


@positional()
@dataclass(frozen=True)
class RandomForestClassifier:
    __doc__ = ("A random forest of classification trees, each grown on a bootstrap sample with random subsets of regressors." + _FOREST_DOC)

    maturity: ClassVar[str] = "beta"
    label: ClassVar[str] = "Random forest classifier"
    kind: ClassVar[str] = "classifier"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    references: ClassVar[tuple[str, ...]] = ("Breiman, L. (2001). Random forests. Machine Learning 45(1), 5-32. doi:10.1023/a:1010933404324",)
    requires: ClassVar[tuple[str, ...]] = ("sklearn",)
    wraps: ClassVar[str] = "sklearn.ensemble.RandomForestClassifier"
    adapter_spec: ClassVar[AdapterSpec] = specs.RANDOM_FOREST_CLASSIFIER

    trees: Annotated[int, Widget("number", min=10, max=5000, help="the number of trees")] = 500
    min_leaf: Annotated[int, Widget("number", min=1, max=100, help="the fewest observations in a leaf (larger: smoother)")] = 5
    max_features: Annotated[float, Widget("number", min=0.1, max=1.0, step=0.1, advanced=True, help="the share of regressors tried at each split")] = 0.5
    folds: Annotated[int, _FOLDS] = 5
    seed: Annotated[int, _SEED] = 0
    balanced: Annotated[bool, _BALANCED] = False
    max_depth: Annotated[int | None, Widget("number", min=1, max=100, advanced=True, help="the deepest a tree grows; empty = no limit")] = None
    min_split: Annotated[int, Widget("number", min=2, max=200, advanced=True, help="the fewest observations a node needs to be split")] = 2
    criterion: Annotated[Literal["gini", "entropy", "log_loss"], Widget(
        "choice", advanced=True, help="the impurity a split reduces: Gini, entropy (log loss is the same)")] = "gini"
    bootstrap: Annotated[bool, Widget("checkbox", advanced=True, help="grow each tree on a bootstrap sample (unticked: on all observations)")] = True
    max_samples: Annotated[float | None, Widget("number", min=0.05, max=1.0, step=0.05, advanced=True,
                                                help="the share of observations in each bootstrap sample; empty = all")] = None
    pruning: Annotated[float, Widget("number", min=0, max=1e6, step=0.001, advanced=True, help="cost-complexity pruning (ccp_alpha); 0 = none")] = 0.0

    backend_options: Annotated[BackendOptions, _OPTIONS] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)

    def _model(self, run: Any) -> Any:
        return _forest_model(self, run, require("sklearn.ensemble").RandomForestClassifier, True)

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedClassifier:
        return _classify(self, eq, data, span, where, weights, missing)


@positional()
@dataclass(frozen=True)
class ExtraTreesClassifier:
    __doc__ = ("Extremely randomised classification trees: each regressor split at a random point, the best of those random splits kept, "
               "every tree grown on the whole sample." + _FOREST_DOC)

    maturity: ClassVar[str] = "beta"
    label: ClassVar[str] = "Extra trees classifier"
    kind: ClassVar[str] = "classifier"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    references: ClassVar[tuple[str, ...]] = (
        "Geurts, P., Ernst, D. and Wehenkel, L. (2006). Extremely randomized trees. Machine Learning 63(1), 3-42. doi:10.1007/s10994-006-6226-1",
    )
    requires: ClassVar[tuple[str, ...]] = ("sklearn",)
    wraps: ClassVar[str] = "sklearn.ensemble.ExtraTreesClassifier"
    adapter_spec: ClassVar[AdapterSpec] = specs.EXTRA_TREES_CLASSIFIER

    trees: Annotated[int, Widget("number", min=10, max=5000, help="the number of trees")] = 500
    min_leaf: Annotated[int, Widget("number", min=1, max=100, help="the fewest observations in a leaf (larger: smoother)")] = 5
    max_features: Annotated[float, Widget("number", min=0.1, max=1.0, step=0.1, advanced=True, help="the share of regressors tried at each split")] = 0.5
    folds: Annotated[int, _FOLDS] = 5
    seed: Annotated[int, _SEED] = 0
    balanced: Annotated[bool, _BALANCED] = False
    max_depth: Annotated[int | None, Widget("number", min=1, max=100, advanced=True, help="the deepest a tree grows; empty = no limit")] = None
    min_split: Annotated[int, Widget("number", min=2, max=200, advanced=True, help="the fewest observations a node needs to be split")] = 2
    criterion: Annotated[Literal["gini", "entropy", "log_loss"], Widget(
        "choice", advanced=True, help="the impurity a split reduces: Gini, entropy (log loss is the same)")] = "gini"
    bootstrap: Annotated[bool, Widget("checkbox", advanced=True, help="grow each tree on a bootstrap sample (unticked: on all observations)")] = False
    max_samples: Annotated[float | None, Widget("number", min=0.05, max=1.0, step=0.05, advanced=True,
                                                help="with bootstrap: the share of observations in each sample; empty = all")] = None
    pruning: Annotated[float, Widget("number", min=0, max=1e6, step=0.001, advanced=True, help="cost-complexity pruning (ccp_alpha); 0 = none")] = 0.0

    backend_options: Annotated[BackendOptions, _OPTIONS] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)
        if self.max_samples is not None and not self.bootstrap:
            raise SpecificationError("max_samples is the share of each bootstrap sample: tick bootstrap, or leave it empty")

    def _model(self, run: Any) -> Any:
        return _forest_model(self, run, require("sklearn.ensemble").ExtraTreesClassifier, False)

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedClassifier:
        return _classify(self, eq, data, span, where, weights, missing)


@positional()
@dataclass(frozen=True)
class GradientBoostingClassifier:
    """Boosted classification trees: small trees fitted one after another to the log loss's gradient, each scaled by the learning rate.

    Each round adds a small tree to the log-odds (with more than two classes, one tree per class), so the
    probabilities come from a sum of trees passed through the logistic (softmax) function. Boosting can overfit as
    rounds are added: the number of trees and the learning rate work together (a smaller rate needs more trees),
    and early stopping can choose the rounds. Depth sets the order of interactions. Judge the fit by the
    cross-validated scores in the summary (expanding windows, each scored on later periods), not the in-sample ones.
    ``fit.importance()`` shows how much the probabilities rely on each regressor, not a causal effect.
    """

    maturity: ClassVar[str] = "beta"
    label: ClassVar[str] = "Boosted trees classifier"
    kind: ClassVar[str] = "classifier"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    references: ClassVar[tuple[str, ...]] = (
        ("Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics 29(5), 1189-1232. "
         "doi:10.1214/aos/1013203451"),
    )
    requires: ClassVar[tuple[str, ...]] = ("sklearn",)
    wraps: ClassVar[str] = "sklearn.ensemble.GradientBoostingClassifier"
    adapter_spec: ClassVar[AdapterSpec] = specs.GRADIENT_BOOSTING_CLASSIFIER

    trees: Annotated[int, Widget("number", min=10, max=5000, help="the number of boosting rounds")] = 300
    learning_rate: Annotated[float, Widget("number", min=0.001, max=1.0, step=0.01, help="the shrinkage of each tree (smaller: slower, smoother)")] = 0.05
    depth: Annotated[int, Widget("number", min=1, max=10, help="the depth of each tree (1: additive in the regressors)")] = 2
    subsample: Annotated[float, Widget("number", min=0.1, max=1.0, step=0.1, advanced=True, help="the share of observations each tree sees")] = 0.8
    folds: Annotated[int, _FOLDS] = 5
    seed: Annotated[int, _SEED] = 0
    min_leaf: Annotated[int, Widget("number", min=1, max=100, advanced=True, help="the fewest observations in a leaf")] = 1
    min_split: Annotated[int, Widget("number", min=2, max=200, advanced=True, help="the fewest observations a node needs to be split")] = 2
    max_features: Annotated[float | None, Widget("number", min=0.1, max=1.0, step=0.1, advanced=True,
                                                 help="the share of regressors tried at each split; empty = all")] = None
    stop_after: Annotated[int | None, Widget("number", min=1, max=1000, advanced=True,
                                             help="stop when this many rounds do not improve the held-out score; empty = no early stopping")] = None
    held_out: Annotated[float, Widget("number", min=0.05, max=0.5, step=0.05, advanced=True, help="the share held out to decide early stopping")] = 0.1
    pruning: Annotated[float, Widget("number", min=0, max=1e6, step=0.001, advanced=True, help="cost-complexity pruning (ccp_alpha); 0 = none")] = 0.0

    backend_options: Annotated[BackendOptions, _OPTIONS] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)

    def _model(self, run: Any) -> Any:
        more = _changed(self, {"min_leaf": ("min_samples_leaf", 1), "min_split": ("min_samples_split", 2), "max_features": ("max_features", None),
                               "stop_after": ("n_iter_no_change", None), "held_out": ("validation_fraction", 0.1), "pruning": ("ccp_alpha", 0.0)})
        return run.call("model", require("sklearn.ensemble").GradientBoostingClassifier, n_estimators=int(self.trees),
                        learning_rate=float(self.learning_rate), max_depth=int(self.depth), subsample=float(self.subsample),
                        random_state=int(self.seed), **more)

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedClassifier:
        return _classify(self, eq, data, span, where, weights, missing)


@positional()
@dataclass(frozen=True)
class NearestNeighboursClassifier:
    """Nearest neighbours: each class's share among the k most similar periods (standardized regressors), as its probability.

    k sets the bias-variance trade-off: few neighbours give jumpy probabilities (with k = 1, only 0 or 1), many
    smooth ones that blur local features. With many regressors no period is truly near another (the curse of
    dimensionality), so keep them few. The regressors are standardized inside each fit, with the training window's
    means and standard deviations. Judge the fit by the cross-validated scores in the summary (expanding windows,
    each scored on later periods), not the in-sample ones.
    """

    maturity: ClassVar[str] = "beta"
    label: ClassVar[str] = "Nearest neighbours classifier"
    kind: ClassVar[str] = "classifier"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    references: ClassVar[tuple[str, ...]] = (
        ("Cover, T. M. and Hart, P. E. (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory 13(1), 21-27. "
         "doi:10.1109/TIT.1967.1053964"),
    )
    requires: ClassVar[tuple[str, ...]] = ("sklearn",)
    wraps: ClassVar[str] = "sklearn.neighbors.KNeighborsClassifier"
    adapter_spec: ClassVar[AdapterSpec] = specs.NEAREST_NEIGHBOURS_CLASSIFIER

    k: Annotated[int, Widget("number", min=1, max=200, help="the number of neighbours counted")] = 10
    distance_weighted: Annotated[bool, Widget("checkbox", help="weight closer neighbours more")] = False
    folds: Annotated[int, _FOLDS] = 5
    power: Annotated[float, Widget("number", min=1, max=10, step=1, advanced=True,
                                   help="the Minkowski distance's power: 1 city-block, 2 straight-line (Euclidean)")] = 2.0

    backend_options: Annotated[BackendOptions, _OPTIONS] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)

    def _model(self, run: Any) -> Any:
        knn = run.call("model", require("sklearn.neighbors").KNeighborsClassifier, n_neighbors=int(self.k),
                       weights="distance" if self.distance_weighted else "uniform", **_changed(self, {"power": ("p", 2.0)}))
        return _scaled(knn)

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedClassifier:
        return _classify(self, eq, data, span, where, weights, missing)


@positional()
@dataclass(frozen=True)
class SupportVectorClassifier:
    """A support vector machine: the boundary between classes with the widest margin in a kernel's feature space, its scores calibrated to probabilities.

    A support vector machine gives a score (the signed distance from the boundary), not a probability. Platt's
    method turns the score into one with a logistic curve fitted to scores the machine did not see: the training
    periods are split in ``calibration_folds`` (stratified, in order), the machine fitted on all but one and scored
    on that one, and the curve fitted to those scores; the machine itself is then fitted on every training period
    (scikit-learn's CalibratedClassifierCV with ensemble=False, which replaces SVC's probability=True). C sets how
    much a misclassified period may bend the boundary; the kernel sets its shape: linear, rbf (gamma sets how local)
    or poly. The regressors are standardized inside each fit, so gamma left at 0 is 1 / p for p regressors (scikit-
    learn's 'scale'). With more than two classes the machine compares each pair. Judge the fit by the
    cross-validated scores in the summary (expanding windows, each scored on later periods), not the in-sample ones.
    """

    maturity: ClassVar[str] = "beta"
    label: ClassVar[str] = "Support vector classifier"
    kind: ClassVar[str] = "classifier"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    references: ClassVar[tuple[str, ...]] = (
        "Cortes, C. and Vapnik, V. (1995). Support-vector networks. Machine Learning 20(3), 273-297. doi:10.1007/BF00994018",
        ("Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. "
         "In Smola, A. J. et al. (eds.), Advances in Large Margin Classifiers, 61-74. MIT Press."),
    )
    requires: ClassVar[tuple[str, ...]] = ("sklearn",)
    wraps: ClassVar[str] = "sklearn.svm.SVC"
    adapter_spec: ClassVar[AdapterSpec] = specs.SUPPORT_VECTOR_CLASSIFIER

    kernel: Annotated[Literal["rbf", "linear", "poly"], Widget(
        "choice", help="the kernel: rbf (radial basis, smooth and local), linear, poly (a polynomial)")] = "rbf"
    C: Annotated[float, Widget("number", min=1e-6, max=1e6, step=0.1, help="the cost of a misclassified period (larger: follows the data more)")] = 1.0
    gamma: Annotated[float, Widget("number", min=0, max=1e6, step=0.01,
                                   help="rbf and poly: the kernel's scale (larger: more local); 0 = 1 / regressors (scikit-learn's 'scale')")] = 0.0
    folds: Annotated[int, _FOLDS] = 5
    balanced: Annotated[bool, _BALANCED] = False
    calibration_folds: Annotated[int, Widget("number", min=2, max=20, advanced=True,
                                             help="the folds of the training periods whose scores fit Platt's logistic curve")] = 5
    degree: Annotated[int, Widget("number", min=1, max=10, advanced=True, show_if=("kernel", ("poly",)), help="poly: the polynomial's degree")] = 3
    coef0: Annotated[float, Widget("number", min=-1e6, max=1e6, step=0.1, advanced=True, show_if=("kernel", ("poly",)),
                                   help="poly: the constant inside the polynomial")] = 0.0

    backend_options: Annotated[BackendOptions, _OPTIONS] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)
        if self.C <= 0 or self.gamma < 0:
            raise SpecificationError("C is above 0 and gamma at least 0 (gamma 0: scikit-learn's 'scale')")

    def _model(self, run: Any) -> Any:
        calibration = require("sklearn.calibration")
        more = _changed(self, {"gamma": ("gamma", 0.0), "degree": ("degree", 3), "coef0": ("coef0", 0.0)})
        svc = run.call("model", require("sklearn.svm").SVC, kernel=self.kernel, C=float(self.C), **_weighting(self), **more)
        return calibration.CalibratedClassifierCV(_scaled(svc), method="sigmoid", cv=int(self.calibration_folds), ensemble=False)

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedClassifier:
        return _classify(self, eq, data, span, where, weights, missing)


CLASSIFIERS = (DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, NearestNeighboursClassifier,
               SupportVectorClassifier)
for _cls in CLASSIFIERS:
    register("methods", _cls, plugin=PLUGIN)
