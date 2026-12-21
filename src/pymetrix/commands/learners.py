"""Dialogs for machine-learning fits: SHAP values, conformal prediction intervals and a settings search (Estimate → Machine learning)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session

_EQUATIONS = "FittedLearner,FittedEquation"


class _Call(Command):
    call_id: ClassVar[str] = ""

    def _arguments(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_call(self) -> Any:
        from ..calls import make_call

        return make_call(self.call_id, output=self.name, recorded_by=self.command_id, **self._arguments())  # type: ignore[attr-defined]

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/SHAP values...")
@dataclass(frozen=True)
class ExplainLearner(_Call):
    """SHAP values: how much each regressor moves each of a learner's predictions away from the average prediction.

    Each prediction is split into a base value (the average prediction) and one contribution per regressor, the
    Shapley values of the regressors; the contributions add up to the prediction exactly. Random forests, boosted
    trees, LightGBM and XGBoost use TreeSHAP, which is exact and needs no sampling. Neural networks and nearest
    neighbours are explained from their predictions, with absent regressors drawn from a background sample of the
    training periods: every subset of regressors is evaluated when there are at most ten, otherwise a seeded sample
    of orderings. The summary ranks the regressors by their mean absolute contribution, beside permutation
    importance in the fit's own window. SHAP values describe what the fitted model does, not causal effects; when
    regressors are correlated, how the credit is shared depends on how an absent regressor is filled in.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, RandomForest, shap_values

        data = Dataset.example("sample_macro")
        fit = Equation("dlog(c) ~ dlog(y) + dlog(c)[-1] + dlog(i)[-1]").fit(data, method=RandomForest(trees=50))
        sv = shap_values(fit)               # TreeSHAP: exact, for each period of the sample
        print(sv.summary())                 # mean |SHAP| by regressor
        sv.values.tail()                    # each regressor's contribution, period by period
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "mean |SHAP|, mean SHAP and its standard deviation by regressor, largest first, and how they were computed"),
        ("Graph", "mean |SHAP| by regressor, and each period's contributions stacked, with the prediction minus the base value"),
        ("Values", "each regressor's contribution in each period, with the base value and the prediction"),
    )
    topics: ClassVar[tuple[str, ...]] = ("shap-values",)
    call_id: ClassVar[str] = "pymetrix:shap_values"

    fit: Annotated[str, Widget("object", source="FittedLearner", help="a fitted learner: random forest, boosted trees, LightGBM, XGBoost, "
                                                                     "neural network or nearest neighbours")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data for periods outside the sample; empty: the fit's own sample")] = ""
    start: Annotated[str, Widget("period", help="the first period explained; empty: the first of the sample or the data")] = ""
    end: Annotated[str, Widget("period", help="the last period explained; empty: the last")] = ""
    explainer: Annotated[Literal["auto", "tree", "exact", "permutation"], Widget(
        "choice", help="auto: TreeSHAP for tree models, else exact up to ten regressors and permutation beyond")] = "auto"
    background: Annotated[int, Widget("number", min=1, max=10000, advanced=True,
                                      help="training periods drawn for absent regressors (not TreeSHAP); all when the sample is no larger")] = 100
    evaluations: Annotated[int, Widget("number", min=0, max=1_000_000, advanced=True,
                                       help="the permutation explainer's model evaluations per period; 0: 500, or more with many regressors")] = 0
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="seed of the background sample and the orderings")] = 0
    name: str = "shap"

    def validate(self, session: Session) -> list[str]:
        missing = [n for n in (self.fit, self.data) if n and n not in session.objects]
        return [f"no object named {n!r}" for n in missing]

    def _arguments(self) -> dict[str, Any]:
        from ..codec import Ref

        out: dict[str, Any] = {"fit": Ref(self.fit)}
        if self.data:
            out["data"] = Ref(self.data)
        if self.start or self.end:
            out["span"] = (self.start or None, self.end or None)
        if self.explainer != "auto":
            out["explainer"] = self.explainer
        for key, default in (("background", 100), ("evaluations", 0), ("seed", 0)):
            if getattr(self, key) != default:
                out[key] = getattr(self, key)
        return out


@command(menu="Estimate/Conformal intervals...")
@dataclass(frozen=True)
class ConformalForecast(_Call):
    """Conformal prediction intervals: intervals that cover the outcome with a chosen probability whatever the model, calibrated on its own errors.

    The last part of the estimation sample (Calibration) is held back: the equation is estimated again on the
    periods before it, with the same method and settings, and its errors on the held-back periods set the width.
    Split conformal takes the interval as the prediction plus or minus the k-th smallest absolute error, k =
    ceil((n + 1)(1 - alpha)) of n; it covers with probability at least 1 - alpha if the held-back periods and the new
    ones are exchangeable. Conformalised quantile regression (boosted trees, LightGBM, XGBoost) calibrates the band
    between two quantile learners instead, so the width changes with the regressors.

    Time series are rarely exchangeable: trends, breaks and changing volatility make past errors a poor guide, and
    the coverage can fall short. Adaptive conformal inference (method aci) goes through the periods in order and,
    after each outcome, widens the next interval if it missed and narrows it if it covered; over T periods the share
    of misses is within (max(alpha, 1 - alpha) + gamma) / (gamma T) of alpha whatever the data, though not in each
    period. The intervals are for static predictions: each period's regressors as observed (one step ahead).

    Expanding window (method expanding) estimates the equation again for each held-back period on every period
    before it, so each error is one a forecaster re-estimating every period would have made, and puts the interval
    around the equation's own predictions; it costs one estimation per held-back period. Exclude leaves the errors of
    some held-back periods (a pandemic) out of the calibration, for any method.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, Ridge, conformal

        data = Dataset.example("sample_macro")
        fit = Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]").fit(data, span=(None, "2015Q4"), method=Ridge(alpha=1.0))
        ci = conformal(fit, data, ("2016Q1", "2019Q4"), alpha=0.1)              # split conformal, 90%
        print(ci.summary())                                                     # the score quantile, coverage, width
        conformal(fit, data, ("2016Q1", "2019Q4"), alpha=0.1, method="aci").frame  # the level adapts to misses
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the method, the calibration periods, the rank and size of the score quantile, the coverage where outcomes are known, the average width"),
        ("Graph", "the prediction with its interval, and the outcome"),
        ("Intervals", "for each period: prediction, lower, upper, outcome, whether it was covered (and the adaptive level)"),
        ("Scores", "the calibration periods' conformity scores"),
    )
    topics: ClassVar[tuple[str, ...]] = ("conformal-prediction",)
    call_id: ClassVar[str] = "pymetrix:conformal"

    fit: Annotated[str, Widget("object", source=_EQUATIONS, help="an estimated equation: a learner, shrinkage or least squares")]
    start: Annotated[str, Widget("period", help="the first period with an interval")]
    end: Annotated[str, Widget("period", help="the last period with an interval")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    alpha: Annotated[float, Widget("number", min=0.001, max=0.5, step=0.01, help="1 - alpha is the coverage: 0.1 gives 90% intervals")] = 0.1
    method: Annotated[Literal["split", "cqr", "aci", "expanding"], Widget(
        "choice", help="split: absolute errors; cqr: quantile learners calibrated (boosted trees, LightGBM, XGBoost); "
                       "aci: adaptive, for series that are not exchangeable; expanding: each error from an estimation on every period before it")] = "split"
    calibration: Annotated[float, Widget("number", min=0.05, max=0.9, step=0.05, help="the share of the sample, at its end, held back to calibrate")] = 0.25
    gamma: Annotated[float, Widget("number", min=0.0001, max=0.5, step=0.001, advanced=True, show_if=("method", ("aci",)),
                                   help="aci: how far the level moves after each period")] = 0.005
    window: Annotated[int, Widget("number", min=0, max=100_000, advanced=True, show_if=("method", ("aci",)),
                                  help="aci: the latest scores used; 0: as many as the calibration periods")] = 0
    exclude_start: Annotated[str, Widget("period", advanced=True,
                                         help="the first held-back period whose error is left out of the calibration (a pandemic); empty = none")] = ""
    exclude_end: Annotated[str, Widget("period", advanced=True,
                                       help="the last held-back period left out; empty = the same as the first")] = ""
    name: str = "intervals"

    def validate(self, session: Session) -> list[str]:
        missing = [n for n in (self.fit, self.data) if n not in session.objects]
        return ([f"no object named {n!r}" for n in missing] + ([] if self.start and self.end else ["give the first and last periods"])
                + (["give the first period to leave out, or neither"] if self.exclude_end and not self.exclude_start else []))

    def _arguments(self) -> dict[str, Any]:
        from ..codec import Ref

        out: dict[str, Any] = {"fit": Ref(self.fit), "data": Ref(self.data), "span": (self.start, self.end)}
        for key, default in (("alpha", 0.1), ("method", "split"), ("calibration", 0.25)):
            if getattr(self, key) != default:
                out[key] = getattr(self, key)
        if self.method == "aci":
            for key, default in (("gamma", 0.005), ("window", 0)):
                if getattr(self, key) != default:
                    out[key] = getattr(self, key)
        if self.exclude_start:
            out["exclude"] = (self.exclude_start, self.exclude_end or self.exclude_start)
        return out



@command(menu="Estimate/Settings search...")
@dataclass(frozen=True)
class TuneLearner(_Call):
    """Settings search: every combination of a grid of a learner's settings, judged by the same cross-validation, the best refitted.

    Each combination of the values in Grid is fitted as Estimate → Equation… would fit it, with the learner's other
    settings as set below: the same expanding windows (Folds), each trained on the periods before it and scored on
    its own later periods, and the same seed. A regression learner is ranked by its cross-validated RMSE; a
    classifier by its cross-validated log loss, Brier score or ROC area. The best combination is then fitted on the
    whole sample. With Cross-validation block_bootstrap, every combination is judged instead on the same bootstrap
    samples of the periods (Draws), each made of circular blocks of consecutive periods (Block; when 0, chosen by
    Automatic block: about the cube root of the sample size, or by the Politis-White rule) and scored on the
    periods it left out; it scores every period, but neighbouring periods leak into training, so it flatters flexible
    learners. With block_holdout, IMFNow's scheme, each sample holds out the first few periods of one block (Held out)
    and trains only on blocks that do not touch them. The chosen error is the smallest of several noisy estimates and so flatters the chosen settings,
    the more so the larger the grid: judge the tuned learner on periods the search did not see, with a backtest or a
    sample held back.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, RandomForest, tune_learner

        data = Dataset.example("sample_macro")
        tuned = tune_learner("dlog(c) ~ dlog(y) + dlog(c)[-1] + dlog(i)[-1]", data, RandomForest(trees=100, seed=1),
                             {"min_leaf": [2, 5, 10], "max_features": [0.5, 1.0]})
        print(tuned.summary())              # each combination's cross-validated RMSE, best first
        tuned.fit                           # the chosen settings, fitted on the whole sample
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each combination's settings, cross-validated scores and in-sample error, ranked, with the choice"),
        ("Graph", "the ranking score of each combination"),
        ("Chosen fit", "the summary of the chosen settings fitted on the whole sample"),
    )
    topics: ClassVar[tuple[str, ...]] = ("learner-tuning", "machine-learning-classifiers")
    call_id: ClassVar[str] = "pymetrix:tune_learner"

    formula: Annotated[str, Widget("formula", help="the equation, as for Estimate → Equation…: the outcome ~ the regressors")]
    grid: Annotated[str, Widget("text", help="each setting searched with its values, e.g. min_leaf=[2, 5, 10], max_features=[0.5, 1.0]")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    method: Annotated[Literal["RandomForest", "ExtraTrees", "DecisionTree", "GradientBoosting", "LightGBM", "XGBoost", "NeuralNetwork",
                              "NearestNeighbours", "SupportVectorMachine", "PLS", "BART", "RandomForestClassifier", "ExtraTreesClassifier",
                              "DecisionTreeClassifier", "GradientBoostingClassifier", "LightGBMClassifier", "XGBoostClassifier",
                              "NearestNeighboursClassifier", "SupportVectorClassifier"], Widget(
        "choice", help="the learner (regression) or classifier (a binary or categorical outcome) whose settings are searched")] = "RandomForest"
    method_settings: Annotated[str, Widget("options", depends_on="method", source="methods",
                                           help="the learner's other settings, the same for every combination")] = ""
    score: Annotated[Literal["auto", "rmse", "log_loss", "brier", "auc"], Widget(
        "choice", help="what ranks the combinations: auto is the RMSE for a learner, the log loss for a classifier")] = "auto"
    start: Annotated[str, Widget("period", help="the first period of the sample; empty: the first with data")] = ""
    end: Annotated[str, Widget("period", help="the last period of the sample; empty: the last")] = ""
    where: Annotated[str, Widget("text", advanced=True, help="a condition on the rows, e.g. year >= 1990; empty = all rows")] = ""
    cv: Annotated[Literal["expanding", "block_bootstrap", "block_holdout"], Widget(
        "choice", label="Cross-validation", help="expanding: the learner's own windows, each scored on later periods; block_bootstrap: "
                                                 "circular blocks drawn with replacement, scored on the periods left out; block_holdout: "
                                                 "a few periods of one block held out, trained on blocks that do not touch them, as IMFNow "
                                                 "(both for regression learners)")] = "expanding"
    draws: Annotated[int, Widget("number", min=2, max=1000, advanced=True, show_if=("cv", ("block_bootstrap", "block_holdout")),
                                 help="the bootstrap samples every combination is judged on")] = 50
    block: Annotated[int, Widget("number", min=0, max=1000, advanced=True, show_if=("cv", ("block_bootstrap", "block_holdout")), empty="Automatic",
                                 help="periods in each block; 0: chosen by Automatic block")] = 0
    block_rule: Annotated[Literal["cube_root", "politis_white", "imfnow"], Widget(
        "choice", label="Automatic block", advanced=True, show_if=("cv", ("block_bootstrap", "block_holdout")),
        help="with Block 0: about the cube root of the sample size, the Politis-White length of the dependent "
             "variable, or that kept at least 4 and at most a quarter of the sample, as IMFNow")] = "cube_root"
    held_out: Annotated[int, Widget("number", min=1, max=100, advanced=True, show_if=("cv", ("block_holdout",)),
                                    help="periods held out at the start of the drawn block (at most a block)")] = 4
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, show_if=("cv", ("block_bootstrap", "block_holdout")),
                                help="seed of the bootstrap draws")] = 0
    name: str = "tuning"

    def validate(self, session: Session) -> list[str]:
        from ..plugins import registry

        errors = [] if self.data in session.objects else [f"no dataset named {self.data!r}"]
        entry = registry("methods").find(self.method)
        if entry is None:
            return errors + [f"unknown method {self.method!r}"]
        if not entry.available:
            errors.append(f"{self.method}: {entry.problem}")
        if self.cv != "expanding" and self.method.endswith("Classifier"):
            errors.append("the block bootstrap and held-out blocks are for regression learners: a classifier is judged on expanding windows")
        if not self.formula.strip():
            errors.append("give the equation")
        try:
            if not self._grid():
                errors.append("give at least one setting to search, e.g. min_leaf=[2, 5, 10]")
        except Exception as exc:  # noqa: BLE001 - shown in the dialog
            errors.append(f"grid: {exc}")
        return errors

    def _grid(self) -> dict[str, list[Any]]:
        from ..forms import parse_options

        _, kw = parse_options(self.grid)
        return {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in kw.items()}

    def _method(self) -> Any:
        from ..forms import build
        from ..plugins import registry

        return build(registry("methods").get(self.method), self.method_settings)

    def _arguments(self) -> dict[str, Any]:
        from ..codec import Ref

        out: dict[str, Any] = {"formula": self.formula.strip(), "data": Ref(self.data), "method": self._method(), "grid": self._grid()}
        if self.start or self.end:
            out["span"] = (self.start or None, self.end or None)
        if self.where.strip():
            out["where"] = self.where.strip()
        if self.score != "auto":
            out["score"] = self.score
        if self.cv != "expanding":
            out["cv"] = self.cv
            out.update({k: getattr(self, k) for k, default in (("draws", 50), ("block", 0), ("seed", 0)) if getattr(self, k) != default})
            if not self.block and self.block_rule != "cube_root":
                out["block"] = "auto" if self.block_rule == "politis_white" else "imfnow"
            if self.cv == "block_holdout" and self.held_out != 4:
                out["held_out"] = self.held_out
        return out
