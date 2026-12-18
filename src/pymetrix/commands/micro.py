"""Dialogs for applied microeconometrics: double machine learning and its sensitivity analysis, causal forests, shift-share IV, interactive fixed effects,
conditional logit (fixed effects for panels, McFadden's for choices), nested and mixed logits, and survival analysis
(Kaplan-Meier, Cox proportional hazards and its survival curves, parametric duration models, competing risks)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from ..errors import SpecificationError
from .._api import complement
from .registry import Command, Widget, command, renamed_fields

if TYPE_CHECKING:
    from .session import Session


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.replace("\n", ",").split(",") if s.strip()]


def _pairs(text: str) -> dict[str, str]:
    """"a: 1, b: 2" as {"a": "1", "b": "2"}."""
    out = {}
    for part in _names(text):
        key, sep, value = part.partition(":")
        if not sep:
            raise SpecificationError(f"{part!r} is not 'name: value'")
        out[key.strip()] = value.strip()
    return out


class _Call(Command):
    call_id: ClassVar[str] = ""

    def _arguments(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call(self.call_id, output=self.name, recorded_by=self.command_id, data=Ref(self.data),  # type: ignore[attr-defined]
                         **self._arguments())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_LEARNER_HELP = ("ols: least squares (a logit for a propensity score), no extra library; lasso, forest, boosting: scikit-learn "
                 '(pip install "pymetrix[ml]"); lightgbm, xgboost: LightGBM or XGBoost (pip install "pymetrix[lightgbm]" "pymetrix[xgboost]")')


@command(menu="Estimate/Double machine learning...")
@dataclass(frozen=True)
class DoubleMachineLearning(_Call):
    """Double/debiased machine learning: the effect of a treatment with many controls, learned flexibly and cross-fitted.

    The controls enter through nuisance functions (the outcome's and the treatment's conditional means, and in the
    interactive model the propensity score) learned by the chosen learners on the other folds; the effect then solves
    a Neyman-orthogonal score, so mistakes in those functions affect it only at second order. The effect is causal
    only if the controls remove all confounding (or, for the partially linear IV model, the instrument is valid given
    them). The partially linear model assumes a constant effect; the interactive model allows any heterogeneity for a
    0/1 treatment and needs overlap (propensities away from 0 and 1: see the trimming). Repeating the sample split and
    taking the median makes the estimate depend less on one random split. With OLS learners the partially linear
    estimate is a cross-fitted Frisch-Waugh-Lovell regression; without cross-fitting (one fold) it is exactly OLS.
    The partially linear models also have the IV-type score, which learns E[Y - theta D|X] instead of E[Y|X]. A
    second cluster series or axis gives two-way clustering (Chiang, Kato, Ma and Sasaki): folds split both ways and a
    variance robust to correlation within either. Next, the sensitivity analysis asks how strong an omitted confounder
    would have to be to change the conclusion.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, double_ml

        data = Dataset.example("card")      # wages, schooling and family background
        fit = double_ml(data, "lwage", "educ", ["exper", "expersq", "black", "south", "smsa", "fatheduc", "motheduc"])
        print(fit.summary())                # the partially linear coefficient on schooling, cross-fitted
        double_ml(data, "lwage", "educ", ["exper", "expersq", "black", "south", "smsa"], model="pliv", instrument="nearc4")
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the effect with its standard error, z, p-value and 95% interval, and the learners and folds used"),
        ("Graph", "each sample split's estimate and interval, and the median aggregate"),
        ("Splits", "the estimate and standard error from each repetition of the sample split"),
        ("Nuisance fit", "the out-of-fold root mean squared error of each nuisance function: compare learners by it"),
    )
    topics: ClassVar[tuple[str, ...]] = ("double-ml",)
    call_id: ClassVar[str] = "pymetrix:double_ml"

    outcome: Annotated[str, Widget("series", depends_on="data", help="the outcome Y")]
    treatment: Annotated[str, Widget("series", depends_on="data", help="the treatment D (0/1 for the interactive model)")]
    controls: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the controls X the nuisance functions depend on: confounders, measured before treatment")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    model: Annotated[Literal["plr", "pliv", "irm"], Widget("choice", help="plr: partially linear; pliv: partially linear IV (needs an instrument); irm: interactive, a 0/1 treatment")] = "plr"
    instrument: Annotated[str, Widget("series", depends_on="data", help="the instrument Z (partially linear IV only)")] = ""
    score: Annotated[Literal["ATE", "ATTE", "partialling out", "IV-type"], Widget("choice", help="interactive model: the average effect (ATE) or the average effect on the treated (ATTE); partially linear models: the partialling-out score (ATE, the default, stands for it) or the IV-type score, which also learns g(X) = E[Y - theta D|X]")] = "ATE"
    learner: Annotated[Literal["ols", "lasso", "forest", "boosting", "lightgbm", "xgboost"], Widget("choice", help=_LEARNER_HELP)] = "ols"
    learner_treatment: Annotated[Literal["", "ols", "lasso", "forest", "boosting", "lightgbm", "xgboost"], Widget("choice", advanced=True, help="the learner for the treatment (and instrument); empty: the same as the outcome's")] = ""
    folds: Annotated[int, Widget("number", advanced=True, min=1, max=20, help="cross-fitting folds; 1 fits the nuisance functions on the whole sample (no cross-fitting)")] = 5
    repeats: Annotated[int, Widget("number", advanced=True, min=1, max=100, help="repetitions of the sample split, aggregated by the median")] = 1
    cluster: Annotated[str, Widget("level", depends_on="data", advanced=True, help="a series or axis to cluster the standard errors (and keep together in folds) by; empty: none")] = ""
    trim: Annotated[float, Widget("number", min=0.0, max=0.2, step=0.01, advanced=True, help="interactive model: propensity scores are kept within [trim, 1 - trim]")] = 0.01
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the folds and the learners")] = 0
    name: str = "dml"
    cluster_second: Annotated[str, Widget("level", depends_on="data", advanced=True, help="a second series or axis for two-way clustering (e.g. firms, then years): folds split both ways, Chiang, Kato, Ma and Sasaki's variance; empty: one-way")] = ""

    def validate(self, session: Session) -> list[str]:
        if self.model == "pliv" and not self.instrument:
            return ["the partially linear IV model needs an instrument"]
        if self.model != "pliv" and self.instrument:
            return ["an instrument goes with the partially linear IV model"]
        if self.model == "irm" and self.score in ("partialling out", "IV-type"):
            return ["the interactive model's score is ATE or ATTE"]
        if self.model != "irm" and self.score == "ATTE":
            return ["the ATT goes with the interactive model; the partially linear models' scores are partialling out and IV-type"]
        if self.cluster_second and not self.cluster:
            return ["a second cluster dimension needs the first"]
        if self.cluster_second and self.cluster_second == self.cluster:
            return ["two-way clusters need two different series or axes"]
        return []

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"outcome": self.outcome, "treatment": self.treatment, "controls": _names(self.controls)}
        if self.model != "plr":
            out["model"] = self.model
        if self.instrument:
            out["instrument"] = self.instrument
        if (self.model == "irm" and self.score != "ATE") or (self.model != "irm" and self.score == "IV-type"):
            out["score"] = self.score
        if self.learner != "ols":
            out["learner"] = self.learner
        if self.learner_treatment:
            out["learner_treatment"] = self.learner_treatment
        for key, default in (("folds", 5), ("repeats", 1), ("trim", 0.01), ("seed", 0)):
            if getattr(self, key) != default:
                out[key] = getattr(self, key)
        if self.cluster:
            out["cluster"] = [self.cluster, self.cluster_second] if self.cluster_second else self.cluster
        return out


@command(menu="Estimate/Causal forest...")
@dataclass(frozen=True)
class FitCausalForest(_Call):
    """Causal forest: how a treatment's effect varies across observations, by honest random forests.

    The forest estimates each observation's effect (the conditional average treatment effect for a 0/1 treatment,
    the conditional partial effect for a continuous one) as it varies with the effect modifiers, with a confidence
    interval. As in double machine learning, the outcome's and the treatment's conditional means are learned by
    cross-fitting and the forest works on the residuals; its trees are honest (one half of each subsample places the
    splits, the other estimates the leaves) and grown in small bags, whose spread gives the intervals. The average
    effect (and, for a 0/1 treatment, the effect on the treated) comes from doubly robust scores. The best linear
    projection says how the effect moves with chosen covariates, and the calibration test whether the forest's
    heterogeneity is real. The effects are causal only if the modifiers and confounders remove all confounding and
    treated and untreated overlap (propensities away from 0 and 1). Individual intervals are pointwise and wide with
    few observations: use the projection and the test for conclusions about heterogeneity.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import Dataset, causal_forest

        data = Dataset.example("card")      # wages, schooling and family background
        cf = causal_forest(data, "lwage", "nearc4", ["exper", "black", "south", "smsa"], confounders=["fatheduc", "motheduc"],
                           trees=500, learner="ols")
        print(cf.summary())                 # the average effect of growing up near a college, and the spread of the effects
        print(cf.blp(["black", "south"]))   # how the effect differs with them
        print(cf.calibration())             # is the heterogeneity real?
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the average effect (and on the treated, for a 0/1 treatment) with standard errors, and the spread of the individual effects"),
        ("Graph", "the distribution of the individual effects, and the variables' importance"),
        ("Effects", "each observation's effect with its standard error and interval (out of bag)"),
        ("Importance", "how often the forest splits on each modifier, weighted towards the first splits"),
        ("Best linear projection", "the effect regressed on the modifiers: how it moves with each"),
        ("Calibration", "the calibration test: is the average right, and is the heterogeneity real?"),
        ("Nuisance fit", "the out-of-fold root mean squared error of the outcome's and treatment's conditional means"),
    )
    topics: ClassVar[tuple[str, ...]] = ("causal-forest", "double-ml")
    call_id: ClassVar[str] = "pymetrix:causal_forest"

    outcome: Annotated[str, Widget("series", depends_on="data", help="the outcome Y")]
    treatment: Annotated[str, Widget("series", depends_on="data", help="the treatment D: 0/1 or continuous")]
    controls: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the effect modifiers X the effect may vary with (they are controlled for, too)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    confounders: Annotated[str, Widget("series", depends_on="data", multiple=True, help="further confounders W, controlled for but not modifying the effect")] = ""
    trees: Annotated[int, Widget("number", min=2, max=100_000, help="honest trees in the forest")] = 2000
    min_leaf: Annotated[int, Widget("number", advanced=True, min=1, max=1000, help="the smallest leaf (of the half that places the splits)")] = 5
    max_features: Annotated[int, Widget("number", advanced=True, min=0, max=10_000, help="modifiers tried at each split; 0: min(sqrt(p) + 20, p), as GRF")] = 0
    sample_fraction: Annotated[float, Widget("number", advanced=True, min=0.05, max=0.5, step=0.05, help="each tree's subsample, as a share of the data (at most 0.5)")] = 0.5
    group_size: Annotated[int, Widget("number", advanced=True, min=2, max=20, help="trees per half-sample (little bag), for the variance")] = 2
    learner: Annotated[Literal["forest", "ols", "lasso", "boosting", "lightgbm", "xgboost"], Widget("choice", help=_LEARNER_HELP)] = "forest"
    learner_treatment: Annotated[Literal["", "ols", "lasso", "forest", "boosting", "lightgbm", "xgboost"], Widget("choice", advanced=True, help="the learner for the treatment; empty: the same as the outcome's")] = ""
    folds: Annotated[int, Widget("number", advanced=True, min=2, max=20, help="cross-fitting folds for the conditional means")] = 5
    cluster: Annotated[str, Widget("level", depends_on="data", advanced=True, help="a series or axis to cluster by: kept together in folds and half-samples; empty: none")] = ""
    trim: Annotated[float, Widget("number", min=0.0, max=0.2, step=0.01, advanced=True, help="0/1 treatment: propensity scores are kept within [trim, 1 - trim]")] = 0.01
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the folds, subsamples and trees")] = 0
    name: str = "cf"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"outcome": self.outcome, "treatment": self.treatment, "controls": _names(self.controls)}
        if self.confounders:
            out["confounders"] = _names(self.confounders)
        for key, default in (("trees", 2000), ("min_leaf", 5), ("sample_fraction", 0.5), ("group_size", 2), ("learner", "forest"), ("folds", 5),
                             ("trim", 0.01), ("seed", 0)):
            if getattr(self, key) != default:
                out[key] = getattr(self, key)
        if self.max_features:
            out["max_features"] = self.max_features
        if self.learner_treatment:
            out["learner_treatment"] = self.learner_treatment
        if self.cluster:
            out["cluster"] = self.cluster
        return out
@command(menu="Estimate/Double ML sensitivity analysis...")
@dataclass(frozen=True)
class DoubleMLSensitivityAnalysis(Command):
    """Sensitivity of a double ML estimate to omitted confounding (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis 2022).

    How strong would a confounder left out of the controls have to be to change the conclusion? Its strength is two
    shares: cf_y, the share of the outcome's residual variation it explains, and cf_d, how much it adds to the
    variation of the Riesz representer (in the partially linear model, the share of the treatment's residual
    variation it explains, relative to what is left); rho, the correlation of the two errors it causes, 1 at worst.
    The estimate then lies within theta +- |rho| sqrt(cf_y cf_d / (1 - cf_d)) S, with S estimated from the fit; the
    confidence bounds add one-sided sampling error at the level. The robustness value RV is the strength (cf_y = cf_d)
    at which the bound reaches the null (0 by default); RVa the strength at which its confidence bound does. To judge
    whether such strengths are plausible, benchmark them against observed controls: the model is refitted without
    each, with the same folds and learners, and the strengths dropping it implies are shown (and on the contour plot).
    For the partially linear regression (either score) and the interactive model's ATE and ATT, as DoubleML's
    sensitivity_analysis and sensitivity_benchmark.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, double_ml, dml_sensitivity

        data = Dataset.example("card")
        fit = double_ml(data, "lwage", "educ", ["exper", "expersq", "black", "south", "smsa", "fatheduc", "motheduc"])
        sens = dml_sensitivity(fit, cf_y=0.03, cf_d=0.03, benchmark=["fatheduc"], data=data)
        print(sens.summary())               # bounds, confidence bounds, robustness values and the benchmark
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the bounds on the effect and their confidence bounds, the robustness values and any benchmarks"),
        ("Graph", "contours of the bound nearest the null over cf_y and cf_d, with the scenario and the benchmarks"),
        ("Bounds", "the lower and upper bound, their standard errors and one-sided confidence bounds"),
    )
    topics: ClassVar[tuple[str, ...]] = ("double-ml",)

    fit: Annotated[str, Widget("object", source="FittedDoubleML", help="a double ML fit: partially linear regression or the interactive model")]
    cf_y: Annotated[float, Widget("number", min=0.0, max=0.99, step=0.01, help="the share of the outcome's residual variation the confounder explains")] = 0.03
    cf_d: Annotated[float, Widget("number", min=0.0, max=0.99, step=0.01, help="the share the confounder adds to the Riesz representer's variation (the treatment's, in the partially linear model)")] = 0.03
    rho: Annotated[float, Widget("number", min=-1.0, max=1.0, step=0.1, help="the correlation of the confounder's two effects; 1 is the worst case")] = 1.0
    schema_version: ClassVar[int] = 2  # 2: level became alpha (1 - level)

    alpha: Annotated[float, Widget("number", min=0.001, max=0.5, step=0.01, advanced=True, help="the size of the one-sided confidence bounds (their level is 1 - alpha)")] = 0.05
    null: Annotated[float, Widget("number", advanced=True, help="the value the robustness values are about (0: no effect)")] = 0.0
    benchmark: Annotated[str, Widget("series", depends_on="data", multiple=True, help="controls to benchmark the strengths against, each dropped in turn (refits the model); empty: none")] = ""
    data: Annotated[str, Widget("object", source="Dataset", help="the data the fit used (for a benchmark)")] = "data"
    name: str = "sensitivity"

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        for key, default in (("cf_y", 0.03), ("cf_d", 0.03), ("rho", 1.0), ("alpha", 0.05), ("null", 0.0)):
            if getattr(self, key) != default:
                extra[key] = getattr(self, key)
        if _names(self.benchmark):
            extra["benchmark"] = _names(self.benchmark)
            extra["data"] = Ref(self.data)
        return make_call("pymetrix:dml_sensitivity", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


renamed_fields("pymetrix:double_ml_sensitivity_analysis", 1, level=("alpha", complement))


@command(menu="Estimate/Shift-share IV...")
@dataclass(frozen=True)
class ShiftShareIV(_Call):
    """Shift-share (Bartik) IV: an endogenous treatment instrumented by regions' exposure shares times industry shocks.

    Regions exposed to the same industries share their shocks, so their errors can be correlated in ways
    region-level robust errors miss: the AKM and BHJ standard errors allow for it (and for clusters of related
    industries), and AKM0 inverts the test with the null imposed, which behaves better with few large shocks or a
    weak instrument. Identification can come from the shocks being as good as random (Borusyak, Hull and Jaravel; the
    shock-level regression shows it) or from the shares being exogenous (Goldsmith-Pinkham, Sorkin and Swift): the
    Rotemberg weights say which industries' shares drive the estimate, to check those first. The 2SLS includes a
    constant and the controls; with shares that do not sum to one, control for their sum.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, shift_share

        rng = np.random.default_rng(0)      # 200 regions' employment shares in 5 industries, and the industries' shocks
        shares = pd.DataFrame(rng.dirichlet(np.ones(5), size=200), columns=["agr", "man", "con", "trd", "svc"])
        shocks = dict(zip(shares.columns, rng.normal(size=5)))
        dx = shares.to_numpy() @ list(shocks.values()) + rng.normal(size=200)
        regions = Dataset.from_frame(shares.assign(dx=dx, dy=0.5 * dx + rng.normal(size=200), region=range(200)), entity="region")
        ss = shift_share(regions, "dy", "dx", list(shocks), shocks)
        print(ss.summary())             # robust, AKM, BHJ standard errors and the AKM0 interval
        print(ss.rotemberg_table())     # the industries that drive the estimate
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the 2SLS estimate with robust, AKM and BHJ standard errors, the AKM0 interval and the first stage"),
        ("Rotemberg weights", "each industry's weight in the estimate and its just-identified estimate; weights sum to one"),
        ("Shock level", "Borusyak, Hull and Jaravel's equivalent IV across industries: the same coefficient"),
    )
    topics: ClassVar[tuple[str, ...]] = ("shift-share",)
    call_id: ClassVar[str] = "pymetrix:shift_share"

    outcome: Annotated[str, Widget("series", depends_on="data", help="the regional outcome")]
    treatment: Annotated[str, Widget("series", depends_on="data", help="the endogenous regional treatment the instrument moves")]
    shares: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True, help="the exposure shares, one series per industry")]
    shocks: Annotated[str, Widget("text", help="one shock per share: 'share: value, ...', or values in the order of the shares")]
    data: Annotated[str, Widget("object", source="Dataset", help="one row per region")] = "data"
    controls: Annotated[str, Widget("series", depends_on="data", multiple=True, help="regional controls (a constant is always included); add the sum of shares when they do not sum to one")] = ""
    weights: Annotated[str, Widget("series", depends_on="data", advanced=True, help="regression weights, e.g. population; empty: equal")] = ""
    shock_clusters: Annotated[str, Widget("text", advanced=True, help="clusters of industries for the AKM and BHJ errors: 'share: cluster, ...'; empty: none")] = ""
    se: Annotated[Literal["akm", "bhj", "robust", "cluster"], Widget("choice", advanced=True, help="the standard error the coefficient carries (all are shown); cluster needs region clusters")] = "akm"
    name: str = "bartik"
    region_clusters: Annotated[str, Widget("series", depends_on="data", advanced=True, help="a series grouping the regions (states, commuting zones) for errors clustered across regions; empty: none")] = ""

    def _shocks(self) -> dict[str, float]:
        shares = _names(self.shares)
        if ":" in self.shocks:
            return {k: float(v) for k, v in _pairs(self.shocks).items()}
        values = [float(v) for v in _names(self.shocks)]
        if len(values) != len(shares):
            raise SpecificationError(f"{len(values)} shocks for {len(shares)} shares")
        return dict(zip(shares, values))

    def validate(self, session: Session) -> list[str]:
        try:
            self._shocks()
            _pairs(self.shock_clusters)
        except ValueError as exc:  # SpecificationError, or a value that is not a number
            return [f"shocks and clusters are 'share: value' pairs or numbers: {exc}"]
        if self.se == "cluster" and not self.region_clusters:
            return ["standard errors clustered by region need Region clusters"]
        return []

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"outcome": self.outcome, "treatment": self.treatment, "shares": _names(self.shares), "shocks": self._shocks()}
        if self.controls.strip():
            out["controls"] = _names(self.controls)
        if self.weights:
            out["weights"] = self.weights
        if self.shock_clusters.strip():
            out["shock_clusters"] = _pairs(self.shock_clusters)
        if self.se != "akm":
            out["se"] = self.se
        if self.region_clusters:
            out["region_clusters"] = self.region_clusters
        return out


@command(menu="Estimate/Interactive fixed effects...")
@dataclass(frozen=True)
class FitInteractiveFE(_Call):
    """Interactive fixed effects (Bai 2009): a panel regression with unobserved common factors whose loadings differ by unit.

    Two-way fixed effects allow for a level per unit and a shock per period common to all units; interactive effects
    let each unit respond differently to common shocks (lambda_i' F_t), and stay consistent when the regressors are
    correlated with them. The factors are estimated with the coefficients by iterating least squares and principal
    components; the number of factors can be chosen by Bai and Ng's criteria. It needs a balanced panel with both
    many units and many periods; with few periods the estimates are biased in 1/T, which the bias correction reduces
    for heteroskedastic errors. Coefficients on regressors that are constant within units or periods, or are
    themselves low-rank, are not identified.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import Dataset, interactive_fe

        panel = Dataset.example("grunfeld")     # 10 firms, 20 years
        ife = interactive_fe(panel, "invest", ["value", "capital"], factors=1, effects="twoway")
        print(ife.summary())
        interactive_fe(panel, "invest", ["value", "capital"], factors="auto", max_factors=3)   # Bai and Ng's ICp1
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the coefficients with Bai's standard errors"),
        ("Graph", "the estimated factors over time"),
        ("Factors and Loadings", "the factors by period and each unit's loadings"),
        ("Number of factors", "Bai and Ng's criteria for 0 to the maximum number of factors, when they chose it"),
    )
    topics: ClassVar[tuple[str, ...]] = ("interactive-fixed-effects",)
    call_id: ClassVar[str] = "pymetrix:interactive_fe"

    outcome: Annotated[str, Widget("series", depends_on="data", help="the dependent series")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the regressors; they may be correlated with the factors")]
    data: Annotated[str, Widget("object", source="Dataset", help="a balanced panel of units and periods")] = "data"
    factors: Annotated[int, Widget("number", min=0, max=20, help="the number of common factors (ignored when chosen by criteria)")] = 1
    choose: Annotated[bool, Widget("checkbox", help="choose the number of factors by Bai and Ng's criterion")] = False
    effects: Annotated[Literal["none", "unit", "time", "twoway"], Widget("choice", help="additive effects removed first: none (a constant), unit, time or both")] = "none"
    cov: Annotated[Literal["robust", "homoskedastic", "cluster"], Widget("choice", help="standard errors: robust to heteroskedasticity, homoskedastic, or clustered by unit")] = "robust"
    bias_correction: Annotated[bool, Widget("checkbox", advanced=True, help="subtract Bai's estimated bias for heteroskedastic errors (B/N + C/T)")] = False
    max_factors: Annotated[int, Widget("number", min=1, max=20, advanced=True, help="the most factors the criteria consider")] = 8
    criterion: Annotated[Literal["icp1", "icp2", "icp3", "pcp1", "pcp2", "pcp3"], Widget("choice", advanced=True, help="Bai and Ng's criterion")] = "icp1"
    name: str = "ife"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"outcome": self.outcome, "regressors": _names(self.regressors), "factors": "auto" if self.choose else self.factors}
        if self.effects != "none":
            out["effects"] = self.effects
        if self.cov != "robust":
            out["cov"] = self.cov
        if self.bias_correction:
            out["bias_correction"] = True
        if self.choose:
            if self.max_factors != 8:
                out["max_factors"] = self.max_factors
            if self.criterion != "icp1":
                out["criterion"] = self.criterion
        return out


@command(menu="Estimate/Conditional logit (fixed effects)...")
@dataclass(frozen=True)
class FitConditionalLogit(_Call):
    """Chamberlain's conditional logit: a 0/1 outcome on regressors with a fixed effect per unit, conditioned away.

    Conditioning on each unit's number of ones removes its fixed effect from the likelihood, so the coefficients are
    consistent with few periods, where a logit with unit dummies is not (the incidental parameters problem). Only
    units whose outcome changes contribute; regressors that do not vary within units are not identified. The
    coefficients are log odds ratios within a unit; marginal effects on probabilities are not identified because they
    depend on the fixed effects.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, conditional_logit

        panel = Dataset.example("wage_panel")       # 545 men, 1980-87
        fit = conditional_logit(panel, "union", ["married", "exper"])
        print(fit.summary())                         # log odds ratios, men whose membership changes
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "coefficients (log odds ratios) with standard errors; the groups used and dropped"),
        ("Odds ratios", "exp(coefficient) with 95% intervals"),
    )
    topics: ClassVar[tuple[str, ...]] = ("conditional-logit",)
    call_id: ClassVar[str] = "pymetrix:conditional_logit"

    outcome: Annotated[str, Widget("series", depends_on="data", help="the 0/1 outcome")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="regressors that vary within units")]
    data: Annotated[str, Widget("object", source="Dataset", help="a panel (or grouped data)")] = "data"
    group: Annotated[str, Widget("level", depends_on="data", advanced=True, help="the groups whose fixed effects are conditioned away; empty: the panel's units")] = ""
    cov: Annotated[Literal["hessian", "cluster"], Widget("choice", help="standard errors from the inverse Hessian, or clustered by group")] = "hessian"
    name: str = "clogit"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"outcome": self.outcome, "regressors": _names(self.regressors)}
        if self.group:
            out["group"] = self.group
        if self.cov != "hessian":
            out["cov"] = self.cov
        return out


@command(menu="Estimate/Choice model (conditional logit)...")
@dataclass(frozen=True)
class FitChoiceLogit(_Call):
    """McFadden's conditional logit: which alternative each decision maker chooses, from attributes of the alternatives.

    The data are long: one row per case and alternative it could choose, with a 0/1 series marking the choice.
    Attributes that vary across alternatives (price, time) have one coefficient each; alternative constants and
    characteristics of the decision maker (income) need one coefficient per alternative but the base. Choice sets may
    differ across cases. The model assumes independence of irrelevant alternatives: the odds between two alternatives
    do not depend on what else is available.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, choice_logit

        rng = np.random.default_rng(0)      # 300 trips by bus, car or train: cost by mode, income by trip
        cost, income = rng.normal(5, 2, (300, 3)), rng.normal(3, 1, (300, 1))
        utility = -0.5 * cost + [0.0, -1.0, 0.2] + [0.0, 0.4, 0.0] * income + rng.gumbel(size=(300, 3))
        trips = Dataset.from_frame(pd.DataFrame({
            "trip": np.repeat(range(300), 3), "mode": ["bus", "car", "train"] * 300, "cost": cost.ravel(),
            "income": np.repeat(income, 3), "chosen": (utility == utility.max(1, keepdims=True)).ravel() * 1.0}), entity=["trip", "mode"])
        fit = choice_logit(trips, "chosen", ["cost"], case="trip", alternative="mode",
                           alternative_constants=True, case_variables=["income"])
        print(fit.summary())
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "coefficients with standard errors, the log likelihood and McFadden's pseudo R-squared"),
        ("Probabilities", "each alternative's fitted probability in each case"),
    )
    topics: ClassVar[tuple[str, ...]] = ("conditional-logit",)
    call_id: ClassVar[str] = "pymetrix:choice_logit"

    choice: Annotated[str, Widget("series", depends_on="data", help="1 for the chosen alternative, 0 for the others")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="attributes that vary across alternatives")]
    data: Annotated[str, Widget("object", source="Dataset", help="long choice data: one row per case and alternative")] = "data"
    case: Annotated[str, Widget("level", depends_on="data", help="the series or axis identifying each choice situation; empty: the first entity axis")] = ""
    alternative: Annotated[str, Widget("level", depends_on="data", help="the series or axis naming the alternatives; empty: the second entity axis")] = ""
    alternative_constants: Annotated[bool, Widget("checkbox", help="a constant for each alternative but the base")] = False
    case_variables: Annotated[str, Widget("series", depends_on="data", multiple=True, help="characteristics of the decision maker, one coefficient per alternative but the base")] = ""
    base: Annotated[str, Widget("text", advanced=True, help="the base alternative; empty: the first")] = ""
    cov: Annotated[Literal["hessian", "cluster"], Widget("choice", advanced=True, help="standard errors from the inverse Hessian, or clustered by case")] = "hessian"
    name: str = "choice"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"choice": self.choice, "regressors": _names(self.regressors)}
        for key in ("case", "alternative"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.alternative_constants:
            out["alternative_constants"] = True
        if self.case_variables.strip():
            out["case_variables"] = _names(self.case_variables)
        if self.base:
            out["base"] = self.base
        if self.cov != "hessian":
            out["cov"] = self.cov
        return out


@command(menu=None)  # Estimate → Conditional logit marginal effects… until 0.1.0a30: Choice model margins…, Margins of: every effect
@dataclass(frozen=True)
class ClogitMarginalEffects(Command):
    """Marginal effects and elasticities after a conditional logit: how the choice probabilities move with each variable.

    After McFadden's choice logit: the derivative of each alternative's probability in each attribute of each
    alternative (own effects on the diagonal, cross effects off it) and in each characteristic of the decision maker,
    with the same as elasticities, averaged over the cases or at the means, with delta-method standard errors. After
    Chamberlain's panel logit the probabilities depend on the fixed effects, which are conditioned away and not
    estimated, so there are no marginal effects: the result gives odds ratios, and, if you give a value for the fixed
    effect, the effects for a unit with that fixed effect (0 is Stata's pu0), labelled as such.

    Discrete changes: tick 0/1 variables for the change in the probabilities when each variable whose values are all
    0 or 1 goes from 0 to 1 (for an attribute, one alternative's at a time: own and cross changes), and list others
    under Changes with the amount, e.g. cost: 1, income: 0.5, for the change from each case's value to that value plus
    the amount, or with two values, cost: 2 4, for the change from 2 to 4. They are computed from the probabilities
    themselves, with delta-method standard errors, and replace the derivatives in the summary (the derivatives stay in
    the tables).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, choice_logit, clogit_effects

        rng = np.random.default_rng(0)      # 300 trips by bus, car or train
        cost = rng.normal(5, 2, (300, 3))
        utility = -0.5 * cost + [0.0, -1.0, 0.2] + rng.gumbel(size=(300, 3))
        trips = Dataset.from_frame(pd.DataFrame({
            "trip": np.repeat(range(300), 3), "mode": ["bus", "car", "train"] * 300, "cost": cost.ravel(),
            "chosen": (utility == utility.max(1, keepdims=True)).ravel() * 1.0}), entity=["trip", "mode"])
        fit = choice_logit(trips, "chosen", ["cost"], alternative_constants=True)
        me = clogit_effects(fit)            # averaged over the trips
        print(me.table("cost"))             # dP(row)/dcost(column)
        print(me.table("cost", "elasticity"))
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "own effects of each attribute and the effects of each characteristic (choice); odds ratios (panel)"),
        ("Graph", "own elasticities with intervals (choice); odds ratios (panel)"),
        ("Effects and Elasticities", "for each attribute, alternatives by alternatives: the change in P(row) for the attribute of the column"),
        ("All", "every effect with its standard error, z, p-value and interval"),
    )
    topics: ClassVar[tuple[str, ...]] = ("conditional-logit",)

    fit: Annotated[str, Widget("object", source="FittedConditionalLogit", help="a conditional logit or choice logit")]
    at: Annotated[Literal["average", "mean"], Widget("choice", help="average the effects over the cases, or evaluate them at the means")] = "average"
    fixed_effect: Annotated[str, Widget("text", advanced=True, help="panel logit only: a value of the fixed effect to show effects at (e.g. 0); empty: odds ratios only")] = ""
    dummy: Annotated[bool, Widget("checkbox", label="0/1 variables", help="discrete changes from 0 to 1 for every variable whose values are all 0 or 1")] = False
    changes: Annotated[str, Widget("text", help="discrete changes by an amount, e.g. cost: 1, income: 0.5 (from each value to the value plus "
                                                "the amount), or between two values, cost: 2 4")] = ""
    name: str = "effects"

    def _changes(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for part in self.changes.replace(";", ",").split(","):
            if not part.strip():
                continue
            name, sep, amount = part.partition(":")
            if not sep or not name.strip():
                raise SpecificationError(f"changes are name: amount, e.g. cost: 1; not {part.strip()!r}")
            values = amount.split()
            out[name.strip()] = (float(values[0]), float(values[1])) if len(values) == 2 else float(amount)  # cost: 2 4, from 2 to 4
        return out

    def validate(self, session: Session) -> list[str]:
        if self.fixed_effect.strip():
            try:
                float(self.fixed_effect)
            except ValueError:
                return [f"the fixed effect is a number, not {self.fixed_effect!r}"]
        try:
            changes = self._changes()
        except ValueError as exc:
            return [f"changes: {exc}"]
        if any(v == 0 for v in changes.values()):
            return ["changes: each amount is a nonzero number"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.at != "average":
            extra["at"] = self.at
        if self.fixed_effect.strip():
            extra["fixed_effect"] = float(self.fixed_effect)
        if self.dummy:
            extra["dummy"] = True
        if self.changes.strip():
            extra["changes"] = self._changes()
        return make_call("pymetrix:clogit_effects", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Choice model margins...")
@dataclass(frozen=True)
class ChoiceMargins(Command):
    """Effects on the choice probabilities at chosen values, after a conditional, nested or mixed logit, as Stata's
    margins with at() after cmclogit.

    At values sets variables to chosen values, e.g. cost: 2 4, income: 3, one profile per combination: an attribute for
    every alternative (or only for the alternative named), a characteristic of the decision maker for the case. At
    each profile: the derivative of each alternative's probability in each variable (own and cross effects of an
    attribute), or, for the variables under Changes, the discrete change, e.g. cost: 2 4 (from 2 to 4) or cost: 1
    (each value plus 1); or, with Predictions, the probabilities themselves. The other variables stay as observed and
    the margins are averaged over the cases (or at their means, not for the mixed logit). Contrast adds each profile
    less the first. The mixed logit's probabilities are simulated with the fit's draws. Delta-method standard errors.

    Margins of every effect, after a conditional logit, gives every marginal effect and elasticity, as Conditional
    logit marginal effects… did until 0.1.0a30: the derivative of each alternative's probability in each attribute of
    each alternative (own and cross effects) and in each characteristic of the decision maker, averaged over the cases
    or at the means, with discrete changes for 0/1 variables and those under Changes. After Chamberlain's panel logit
    it gives odds ratios, and the effects at a value of the fixed effect if one is given (0 is Stata's pu0).
    """

    maturity: ClassVar[str] = "beta"
    dialog_title: ClassVar[str] = "Choice model margins"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, choice_logit, choice_margins

        rng = np.random.default_rng(0)      # 300 trips by bus, car or train
        cost = rng.normal(5, 2, (300, 3))
        utility = -0.5 * cost + [0.0, -1.0, 0.2] + rng.gumbel(size=(300, 3))
        trips = Dataset.from_frame(pd.DataFrame({
            "trip": np.repeat(range(300), 3), "mode": ["bus", "car", "train"] * 300, "cost": cost.ravel(),
            "chosen": (utility == utility.max(1, keepdims=True)).ravel() * 1.0}), entity=["trip", "mode"])
        fit = choice_logit(trips, "chosen", ["cost"], alternative_constants=True)
        print(choice_margins(fit, at={"cost": [2, 4]}, alternative="car", contrast=True))   # effects of the car's cost at 2 and 4
        print(choice_margins(fit, change={"cost": (2, 4)}))                                # discrete changes from 2 to 4
        print(choice_margins(fit, at={"cost": [2, 4]}, predict=True))                      # the probabilities at each profile
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Margins", "the effects (or probabilities) at each profile, with standard errors, z, p-values and intervals; with Contrast, "
                    "each profile less the first"),
    )
    topics: ClassVar[tuple[str, ...]] = ("conditional-logit", "margins")

    fit: Annotated[str, Widget("object", source="FittedConditionalLogit, FittedNestedLogit, FittedMixedLogit",
                               help="a choice logit, nested logit or mixed logit")]
    kind: Annotated[Literal["effects", "predictions", "every effect"],
                    Widget("choice", label="Margins of",
                           help="effects: marginal effects at the values chosen; predictions: each alternative's probability; "
                                "every effect: every marginal effect and elasticity of a conditional logit (odds ratios "
                                "after a panel logit)")] = "effects"
    values: Annotated[str, Widget("text", label="At values", show_if=("kind", ("effects", "predictions")),
                                  help="variables at chosen values, e.g. cost: 2 4, income: 3 (one profile per combination)")] = ""
    alternative: Annotated[str, Widget("text", show_if=("kind", ("effects", "predictions")),
                                       help="set and change the attributes of this alternative only; empty: of every alternative")] = ""
    dydx: Annotated[str, Widget("text", label="Effects of", show_if=("kind", ("effects",)),
                                help="the variables to give effects of, e.g. cost, income; empty: all")] = ""
    change: Annotated[str, Widget("text", label="Changes", help="discrete changes, e.g. cost: 2 4 (from 2 to 4), income: 1 (each value plus 1)")] = ""
    contrast: Annotated[bool, Widget("checkbox", show_if=("kind", ("effects", "predictions")),
                                     help="add each profile's margins less the first profile's")] = False
    atmeans: Annotated[bool, Widget("checkbox", advanced=True, label="Other variables at their means",
                                    help="the other variables at their means rather than as observed (not for the mixed logit)")] = False
    name: str = "cmargins"
    # 0.1.0a30: Margins of every effect, as Conditional logit marginal effects… had them
    dummy: Annotated[bool, Widget("checkbox", label="0/1 variables", show_if=("kind", ("every effect",)),
                                  help="discrete changes from 0 to 1 for every variable whose values are all 0 or 1")] = False
    fixed_effect: Annotated[str, Widget("text", advanced=True, show_if=("kind", ("every effect",)),
                                        help="panel logit only: a value of the fixed effect to show effects at (e.g. 0); empty: odds "
                                             "ratios only")] = ""

    def _every(self) -> ClogitMarginalEffects:
        return ClogitMarginalEffects(self.fit, at="mean" if self.atmeans else "average", fixed_effect=self.fixed_effect,
                                     dummy=self.dummy, changes=self.change, name=self.name)

    def _values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, text in _pairs(self.values).items():
            numbers = [float(v) for v in text.replace(";", " ").split()]
            if not numbers:
                raise SpecificationError(f"at values: {key} has no values")
            out[key] = numbers[0] if len(numbers) == 1 else numbers
        return out

    def _changes(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, text in _pairs(self.change).items():
            parts = text.split()
            if len(parts) == 2:
                out[key] = (float(parts[0]), float(parts[1]))
            elif len(parts) == 1:
                out[key] = float(parts[0])
            else:
                raise SpecificationError(f"changes: {key}: two values or an amount; not {text!r}")
        return out

    def validate(self, session: Session) -> list[str]:
        if self.kind == "every effect":
            fit = session.objects.get(self.fit)
            if fit is not None and type(fit).__name__ != "FittedConditionalLogit":
                return ["every effect is for a conditional or choice logit: choose effects or predictions for a nested or mixed logit"]
            return self._every().validate(session)
        try:
            values = self._values()
            changes = self._changes()
        except (SpecificationError, ValueError) as exc:
            return [str(exc)]
        if any(v == 0 for v in changes.values()):
            return ["changes: each amount is a nonzero number"]
        if self.kind == "predictions" and (self.dydx.strip() or self.change.strip()):
            return ["predictions take no Effects of or Changes"]
        if self.contrast and not any(isinstance(v, list) for v in values.values()):
            return ["Contrast compares profiles: give a variable two or more values under At values"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        values = self._values()
        if values:
            extra["at"] = values
        if self.kind == "effects" and self.dydx.strip():
            extra["dydx"] = _names(self.dydx)
        if self.kind == "effects" and self.change.strip():
            extra["change"] = self._changes()
        if self.alternative.strip():
            extra["alternative"] = self.alternative.strip()
        if self.kind == "predictions":
            extra["predict"] = True
        if self.contrast:
            extra["contrast"] = True
        if self.atmeans:
            extra["atmeans"] = True
        if self.kind == "every effect":
            from dataclasses import replace

            return replace(self._every().to_call(), source=self.command_id)  # recorded by this dialog
        return make_call("pymetrix:choice_margins", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Choice model IIA test (Hausman-McFadden)...")
@dataclass(frozen=True)
class IIATest(Command):
    """Hausman and McFadden's test of the independence of irrelevant alternatives after a conditional logit.

    The model is estimated again without the alternatives named (and without the cases that chose them). Under IIA
    the coefficients the two fits share are the same in the population, the full fit's being the more efficient; the
    test is Hausman's quadratic form in their difference, chi-squared with as many degrees of freedom as the rank of
    the difference of their covariances. The shared coefficients are the attributes', and, when the base alternative
    is kept, the constants and characteristics of the alternatives kept. When the difference of the covariances is
    not positive definite, as can happen in a sample, the statistic uses a generalised inverse, as Stata's hausman
    does, and the result says so; a negative statistic means the data do not meet the test's assumptions.
    """

    maturity: ClassVar[str] = "beta"
    dialog_title: ClassVar[str] = "IIA test (Hausman-McFadden)"
    example: ClassVar[str] = """
        from statsmodels.datasets import modechoice
        from pymetrix import Dataset, choice_logit, hausman_mcfadden

        df = modechoice.load_pandas().data   # Greene and Hensher's 210 travellers: air, train, bus or car
        df["mode"] = df["mode"].map({1: "air", 2: "train", 3: "bus", 4: "car"})
        modes = Dataset.from_frame(df, entity=["individual", "mode"])
        fit = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True)
        print(hausman_mcfadden(fit, drop="air"))
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Test", "the statistic, degrees of freedom and p-value, the coefficients compared, and whether the covariance difference "
                 "was positive definite"),
    )
    topics: ClassVar[tuple[str, ...]] = ("conditional-logit",)

    fit: Annotated[str, Widget("object", source="FittedConditionalLogit", help="a choice logit (McFadden's conditional logit)")]
    drop: Annotated[str, Widget("text", label="Leave out", help="the alternatives to leave out, e.g. air (several: air, bus)")] = ""
    coefficients: Annotated[str, Widget("text", advanced=True, help="the coefficients to compare, e.g. cost, time; empty: all the fits share")] = ""
    name: str = "iia"

    def _drop(self) -> Any:
        names = [n for n in self.drop.replace(";", ",").replace(",", " ").split() if n]
        return names[0] if len(names) == 1 else names

    def validate(self, session: Session) -> list[str]:
        return [] if self._drop() else ["Leave out: name the alternatives to leave out, e.g. air"]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.coefficients.strip():
            extra["coefficients"] = _names(self.coefficients)
        return make_call("pymetrix:hausman_mcfadden", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), drop=self._drop(), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Margins...")
@dataclass(frozen=True)
class Margins(Command):
    """Marginal effects and predictive margins after an equation, as Stata's margins: at chosen values, with discrete
    changes, and through interactions and transformed terms.

    For a linear equation, logit, probit, Poisson, Tobit, the count models and the ordered and multinomial models.
    Effects: the change in E[y] or in the probabilities for a small change in each variable (a 0/1 variable: from 0 to
    1), averaged over the sample or at the means. Predictions: the predicted E[y] or probabilities themselves
    (predictive margins).

    At values sets variables to chosen values, e.g. age: 30 40 50, female: 1, for one row per combination (a profile);
    the other variables stay at their observed values, or at their means. Changes gives discrete changes in place of
    derivatives: income: 10 20 (from 10 to 20), educ: 1 (each value plus 1) or age: sd (plus one standard deviation).
    Contrast adds each profile's effects less the first profile's: the effect of x at z = 1 less at z = 0, with its
    standard error.

    Effects are with respect to variables, not terms: with x, x^2 and x*z in the equation, the effect of x goes
    through all three, as with Stata's factor variables. A variable that is not a term on its own (log(w) alone)
    needs the data the equation was estimated on. Delta-method standard errors.
    """

    maturity: ClassVar[str] = "beta"
    dialog_title: ClassVar[str] = "Marginal effects and margins"
    example: ClassVar[str] = """
        from pymetrix import ML, Dataset, Equation, marginal_effects, predictive_margins
        from pymetrix.estimation import Logit

        mroz = Dataset.example("mroz")
        fit = Equation("inlf ~ educ + exper + exper^2 + age + kidslt6", family=Logit()).fit(mroz, method=ML())
        print(marginal_effects(fit))                                   # exper's effect goes through exper and exper^2
        print(marginal_effects(fit, at={"age": [30, 40, 50]}, dydx=["educ"], contrast=True))  # at three ages, and the differences
        print(marginal_effects(fit, change={"educ": (12, 16), "exper": "sd"}))                # discrete changes
        print(predictive_margins(fit, at={"kidslt6": [0, 1, 2]}))      # the probability of working with 0, 1 and 2 young children
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Margins", "the effect (or the predicted value) of each variable at each profile, with its standard error, z, p-value "
                    "and interval; with Contrast, each profile less the first"),
    )
    topics: ClassVar[tuple[str, ...]] = ("margins", "maximum-likelihood")

    fit: Annotated[str, Widget("object", source="FittedEquation", help="a linear equation, logit, probit, count, Tobit, ordered or multinomial model")]
    kind: Annotated[Literal["effects", "predictions"], Widget("choice", label="Margins of",
                                                              help="effects: marginal effects; predictions: the predicted outcome (predictive margins)")] = "effects"
    at: Annotated[Literal["average", "mean"], Widget("choice", label="Other variables",
                                                     help="average: at their observed values, averaged over the sample; mean: at their means")] = "average"
    values: Annotated[str, Widget("text", label="At values", help="variables at chosen values, e.g. age: 30 40 50, female: 1 (one row per combination)")] = ""
    dydx: Annotated[str, Widget("text", label="Effects of", help="the variables to give effects of, e.g. educ, age; empty: all")] = ""
    change: Annotated[str, Widget("text", label="Changes", help="discrete changes, e.g. income: 10 20, educ: 1, age: sd (between two values, by an amount, by one SD)")] = ""
    contrast: Annotated[bool, Widget("checkbox", help="add each profile's margins less the first profile's")] = False
    data: Annotated[str, Widget("object", source="Dataset", help="the estimation data: needed only for a variable that is not a term on its own, as w in log(w)")] = ""
    terms: Annotated[bool, Widget("checkbox", advanced=True, label="Each term on its own", help="vary each term on its own (x and x^2 separately), as before")] = False
    name: str = "margins"

    def _values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, text in _pairs(self.values).items():
            numbers = [float(v) for v in text.replace(";", " ").split()]
            if not numbers:
                raise SpecificationError(f"at values: {key} has no values")
            out[key] = numbers[0] if len(numbers) == 1 else numbers
        return out

    def _changes(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, text in _pairs(self.change).items():
            parts = text.split()
            if len(parts) == 1 and parts[0].lower() == "sd":
                out[key] = "sd"
            elif len(parts) == 2:
                out[key] = (float(parts[0]), float(parts[1]))
            elif len(parts) == 1:
                out[key] = float(parts[0])
            else:
                raise SpecificationError(f"changes: {key}: two values, an amount or sd; not {text!r}")
        return out

    def validate(self, session: Session) -> list[str]:
        try:
            self._values()
            self._changes()
        except (SpecificationError, ValueError) as exc:
            return [str(exc)]
        if self.kind == "predictions" and (self.dydx.strip() or self.change.strip()):
            return ["predictions take no Effects of or Changes"]
        if self.contrast and not any(isinstance(v, list) for v in self._values().values()):
            return ["Contrast compares profiles: give a variable two or more values under At values"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        values = self._values()
        extra: dict[str, Any] = {}
        if values:
            extra["at"] = values
            if self.at == "mean":
                extra["atmeans"] = True
        elif self.at != "average":
            extra["at"] = self.at
        if self.data:
            extra["data"] = Ref(self.data)
        if self.contrast:
            extra["contrast"] = True
        if self.kind == "predictions":
            return make_call("pymetrix:predictive_margins", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), **extra)
        if self.dydx.strip():
            extra["dydx"] = _names(self.dydx)
        if self.change.strip():
            extra["change"] = self._changes()
        if self.terms:
            extra["terms"] = True
        return make_call("pymetrix:marginal_effects", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_CHOICE_EXAMPLE = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, nested_logit

        rng = np.random.default_rng(0)      # 500 trips by car, bus or train; bus and train share a nest
        n = 500
        cost = rng.normal(5, 2, (n, 3))
        public = 0.7 * rng.gumbel(size=(n, 1))   # an unobserved taste for public transport, shared by bus and train
        utility = -0.5 * cost + [0.0, -0.5, -0.3] + [0, 1, 1] * public + rng.gumbel(size=(n, 3)) * [1.0, 0.5, 0.5]
        trips = Dataset.from_frame(pd.DataFrame({
            "trip": np.repeat(range(n), 3), "mode": ["car", "bus", "train"] * n, "cost": cost.ravel(),
            "nest": ["private", "public", "public"] * n,
            "chosen": (utility == utility.max(1, keepdims=True)).ravel() * 1.0}), entity=["trip", "mode"])
"""


@command(menu="Estimate/Nested logit...")
@dataclass(frozen=True)
class FitNestedLogit(_Call):
    """The nested logit: a choice model in which alternatives in the same nest are closer substitutes.

    Alternatives are grouped in nests (bus and train in "public", car in "private"); the unobserved utilities of the
    alternatives in a nest are correlated, so the independence of irrelevant alternatives holds within a nest but not
    across nests. Each nest has a dissimilarity (log-sum) parameter lambda: 1 is the conditional logit; between 0 and 1
    is consistent with utility maximisation, near 0 the nest's alternatives are near-perfect substitutes. A nest of one
    alternative has no lambda (it is fixed at 1). The model is in McFadden's form consistent with utility maximisation
    (RU2), estimated by full-information maximum likelihood; the likelihood-ratio test of every lambda = 1 is a test of
    IIA. The data are long, as for the choice model (conditional logit).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _CHOICE_EXAMPLE + """
        fit = nested_logit(trips, "chosen", ["cost"], nests="nest", alternative_constants=True)
        print(fit.summary())                # lambda:public below 1; the LR test of IIA
        print(fit.nest_table())
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "coefficients and the nests' lambdas with standard errors, the log likelihood and the LR test of IIA"),
        ("Nests", "each nest's alternatives and lambda, with a test of lambda = 1"),
        ("Marginal effects", "own derivatives of the probabilities, averaged over the cases (cross effects: marginal_effects())"),
    )
    topics: ClassVar[tuple[str, ...]] = ("nested-and-mixed-logit", "conditional-logit")
    call_id: ClassVar[str] = "pymetrix:nested_logit"

    choice: Annotated[str, Widget("series", depends_on="data", help="1 for the chosen alternative, 0 for the others")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="attributes that vary across alternatives")]
    nests: Annotated[str, Widget("level", depends_on="data", help="the series naming each alternative's nest (the same for an alternative in every case)")]
    data: Annotated[str, Widget("object", source="Dataset", help="long choice data: one row per case and alternative")] = "data"
    case: Annotated[str, Widget("level", depends_on="data", help="the series or axis identifying each choice situation; empty: the first entity axis")] = ""
    alternative: Annotated[str, Widget("level", depends_on="data", help="the series or axis naming the alternatives; empty: the second entity axis")] = ""
    alternative_constants: Annotated[bool, Widget("checkbox", help="a constant for each alternative but the base")] = False
    case_variables: Annotated[str, Widget("series", depends_on="data", multiple=True, help="characteristics of the decision maker, one coefficient per alternative but the base")] = ""
    dissimilarity: Annotated[Literal["free", "equal", "one"], Widget("choice", help="a lambda for each nest, one lambda for every nest, or every lambda 1 (the conditional logit)")] = "free"
    base: Annotated[str, Widget("text", advanced=True, help="the base alternative; empty: the first")] = ""
    cov: Annotated[Literal["hessian", "cluster"], Widget("choice", advanced=True, help="standard errors from the inverse Hessian, or clustered by case")] = "hessian"
    name: str = "nested"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"choice": self.choice, "regressors": _names(self.regressors), "nests": self.nests}
        for key in ("case", "alternative"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.alternative_constants:
            out["alternative_constants"] = True
        if self.case_variables.strip():
            out["case_variables"] = _names(self.case_variables)
        if self.base:
            out["base"] = self.base
        if self.dissimilarity != "free":
            out["dissimilarity"] = self.dissimilarity
        if self.cov != "hessian":
            out["cov"] = self.cov
        return out


@command(menu="Estimate/Mixed logit...")
@dataclass(frozen=True)
class FitMixedLogit(_Call):
    """The mixed (random-parameters) logit: a choice model whose coefficients vary across decision makers.

    Each random coefficient is normal or lognormal (positive: give the negative of a price) across decision makers,
    uncorrelated or correlated; with repeated choices by the same decision maker (a panel), their choices share one
    draw of the coefficients, which captures persistent tastes. The model does not assume the independence of
    irrelevant alternatives. It is estimated by simulated maximum likelihood: the probabilities are averaged over
    draws of the coefficients, Halton draws by default (deterministic) or pseudo-random ones from the seed. Too few
    draws bias the estimates: check them with more. The result has each random coefficient's mean, median and
    standard deviation, and each decision maker's conditional mean given their choices.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, mixed_logit

        rng = np.random.default_rng(0)      # 300 people, 5 choices each among three products
        people, tasks = 300, 5
        n = people * tasks
        taste = np.repeat(1.0 + 0.8 * rng.standard_normal(people), tasks)   # quality matters more to some
        price, quality = rng.uniform(0, 4, (n, 3)), rng.normal(0, 1, (n, 3))
        utility = -0.6 * price + taste[:, None] * quality + rng.gumbel(size=(n, 3))
        shop = Dataset.from_frame(pd.DataFrame({
            "person": np.repeat(range(people), 3 * tasks), "task": np.repeat(range(n), 3), "product": ["a", "b", "c"] * n,
            "price": price.ravel(), "quality": quality.ravel(),
            "chosen": (utility == utility.max(1, keepdims=True)).ravel() * 1.0}), entity=["task", "product"])
        fit = mixed_logit(shop, "chosen", ["price", "quality"], random={"quality": "normal"}, panel="person", draws=200)
        print(fit.summary())                # sd.quality: the spread of tastes for quality
        print(fit.random_coefficients())
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "fixed coefficients, the random coefficients' means and standard deviations (or Cholesky factor), the log likelihood"),
        ("Random coefficients", "each random coefficient's mean, median and standard deviation, and correlations"),
        ("Individual", "each decision maker's conditional mean of each random coefficient, given their choices"),
        ("Marginal effects", "own derivatives of the probabilities, integrated over the coefficients and averaged over the cases"),
    )
    topics: ClassVar[tuple[str, ...]] = ("nested-and-mixed-logit", "conditional-logit")
    call_id: ClassVar[str] = "pymetrix:mixed_logit"

    choice: Annotated[str, Widget("series", depends_on="data", help="1 for the chosen alternative, 0 for the others")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="attributes that vary across alternatives")]
    random: Annotated[str, Widget("text", help="random coefficients and their distributions, e.g. time: normal, mprice: lognormal")]
    data: Annotated[str, Widget("object", source="Dataset", help="long choice data: one row per case and alternative")] = "data"
    panel: Annotated[str, Widget("level", depends_on="data", help="the decision maker, whose choices share one draw of the coefficients; empty: each case its own")] = ""
    case: Annotated[str, Widget("level", depends_on="data", help="the series or axis identifying each choice situation; empty: the first entity axis")] = ""
    alternative: Annotated[str, Widget("level", depends_on="data", help="the series or axis naming the alternatives; empty: the second entity axis")] = ""
    alternative_constants: Annotated[bool, Widget("checkbox", help="a constant for each alternative but the base")] = False
    case_variables: Annotated[str, Widget("series", depends_on="data", multiple=True, help="characteristics of the decision maker, one fixed coefficient per alternative but the base")] = ""
    correlated: Annotated[bool, Widget("checkbox", help="correlated random coefficients (the Cholesky factor of their covariance)")] = False
    draws: Annotated[int, Widget("number", min=1, help="draws per decision maker; more is more accurate and slower")] = 500
    draw_type: Annotated[Literal["halton", "random", "scrambled_halton", "sobol"], Widget("choice", advanced=True, help="Halton sequences (deterministic), pseudo-random draws from the seed, or scrambled Halton or Sobol sequences (scrambled from the seed)")] = "halton"
    seed: Annotated[int, Widget("number", advanced=True, help="the seed of pseudo-random draws")] = 0
    base: Annotated[str, Widget("text", advanced=True, help="the base alternative; empty: the first")] = ""
    cov: Annotated[Literal["hessian", "cluster"], Widget("choice", advanced=True, help="standard errors from the inverse Hessian, or clustered by decision maker")] = "hessian"
    name: str = "mixed"

    def validate(self, session: Session) -> list[str]:
        try:
            pairs = _pairs(self.random)
        except SpecificationError as exc:
            return [f"random: {exc}"]
        if not pairs:
            return ["random: name at least one random coefficient, e.g. time: normal"]
        bad = [v for v in pairs.values() if v not in ("normal", "lognormal")]
        return [f"random: a distribution is normal or lognormal, not {bad[0]!r}"] if bad else []

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"choice": self.choice, "regressors": _names(self.regressors), "random": _pairs(self.random)}
        for key in ("panel", "case", "alternative"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.alternative_constants:
            out["alternative_constants"] = True
        if self.case_variables.strip():
            out["case_variables"] = _names(self.case_variables)
        if self.base:
            out["base"] = self.base
        if self.correlated:
            out["correlated"] = True
        if self.draws != 500:
            out["draws"] = self.draws
        if self.draw_type != "halton":
            out["draw_type"] = self.draw_type
            out["seed"] = self.seed
        if self.cov != "hessian":
            out["cov"] = self.cov
        return out


@command(menu="Estimate/Kaplan-Meier survival...")
@dataclass(frozen=True)
class FitKaplanMeier(_Call):
    """Kaplan-Meier survival curves, by group, with the log-rank test of equal survival.

    The data are one row per subject: the time to the event or to censoring, and whether the event happened (1) or
    the subject was censored (0). The curve is the product-limit estimate of the probability of surviving past each
    time; censored subjects count among those at risk until they leave. The log-rank test compares the events
    observed in each group with those expected if survival were the same in every group (within strata if given);
    the Wilcoxon (Gehan-Breslow) and Tarone-Ware versions weight early differences more. An entry time handles
    subjects who join the risk set late (left truncation).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import pandas as pd
        from pymetrix import Dataset, kaplan_meier

        # Freireich et al. (1963): weeks in remission of leukaemia patients on 6-MP or placebo (0: still in remission)
        weeks = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35,
                 1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
        relapse = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0] + [1] * 21
        trial = Dataset.from_frame(pd.DataFrame({"patient": range(42), "weeks": weeks, "relapse": relapse,
                                                 "drug": ["6-MP"] * 21 + ["placebo"] * 21}), entity=["patient"])
        km = kaplan_meier(trial, "weeks", "relapse", group="drug")
        print(km.summary())                 # medians by group; log-rank chi-squared 16.79
        km.plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "subjects, events and median survival with its interval, by group; the log-rank test"),
        ("Graph", "the survival curves with their intervals"),
        ("Survival table", "at each event time: at risk, events, S(t), its standard error and interval"),
    )
    topics: ClassVar[tuple[str, ...]] = ("survival-analysis",)
    call_id: ClassVar[str] = "pymetrix:kaplan_meier"

    duration: Annotated[str, Widget("series", depends_on="data", help="time to the event or to censoring")]
    event: Annotated[str, Widget("series", depends_on="data", help="1 if the event happened, 0 if censored")]
    data: Annotated[str, Widget("object", source="Dataset", help="one row per subject")] = "data"
    group: Annotated[str, Widget("level", depends_on="data", help="a curve for each value, and the test across them; empty: one curve")] = ""
    entry: Annotated[str, Widget("series", depends_on="data", advanced=True, help="entry time (left truncation): at risk only after it; empty: from 0")] = ""
    strata: Annotated[str, Widget("level", depends_on="data", advanced=True, help="test across groups within these strata")] = ""
    test: Annotated[Literal["logrank", "wilcoxon", "tarone-ware"], Widget("choice", help="the test of equal survival across groups")] = "logrank"
    interval: Annotated[Literal["log-log", "log", "plain"], Widget("choice", advanced=True, help="the scale of the pointwise intervals")] = "log-log"
    bands: Annotated[bool, Widget("checkbox", advanced=True, help="Hall-Wellner simultaneous 95% bands as well")] = False
    name: str = "km"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"duration": self.duration, "event": self.event}
        for key in ("group", "entry", "strata"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.test != "logrank":
            out["test"] = self.test
        if self.interval != "log-log":
            out["interval"] = self.interval
        if self.bands:
            out["bands"] = True
        return out


@command(menu="Estimate/Cox proportional hazards...")
@dataclass(frozen=True)
class FitCoxPH(_Call):
    """Cox's proportional hazards regression: how regressors shift the hazard of an event, whatever its baseline shape.

    The hazard of subject i at time t is a baseline hazard, left unspecified, times exp(x_i'beta): exp(coefficient)
    is the hazard ratio of a unit change in a regressor, the same at every time. It is estimated by partial
    likelihood, with Breslow's or Efron's handling of events at the same time (Efron's is closer to the exact
    likelihood when there are many ties). Strata give each stratum its own baseline hazard; an entry time handles
    left truncation; robust standard errors allow for misspecification and clustered ones for dependence within
    clusters. The proportional-hazards tab tests whether each effect is constant over time (Grambsch and Therneau's
    test from the scaled Schoenfeld residuals). Time-varying covariates: give a row for each spell over which a
    subject's covariates are constant, the entry time its start and the duration its end (the event 1 only on the
    spell it ends), and the subject under Subject; robust errors then cluster on the subject. Next, survival curves
    at chosen values of the regressors.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import pandas as pd
        from pymetrix import Dataset, cox_ph

        weeks = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35,
                 1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
        relapse = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0] + [1] * 21
        trial = Dataset.from_frame(pd.DataFrame({"patient": range(42), "weeks": weeks, "relapse": relapse,
                                                 "placebo": [0] * 21 + [1] * 21}), entity=["patient"])
        cox = cox_ph(trial, "weeks", "relapse", ["placebo"])     # Breslow: 1.509 (s.e. 0.410)
        print(cox.hazard_ratios())          # placebo patients relapse about 4.5 times as fast
        print(cox.ph_test())
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "coefficients with standard errors, the log partial likelihood and the LR test"),
        ("Hazard ratios", "exp(coefficient) with 95% intervals"),
        ("Proportional hazards", "Grambsch and Therneau's test for each regressor and globally"),
        ("Baseline", "the baseline cumulative hazard and survival, by stratum"),
    )
    topics: ClassVar[tuple[str, ...]] = ("survival-analysis",)
    call_id: ClassVar[str] = "pymetrix:cox_ph"

    duration: Annotated[str, Widget("series", depends_on="data", help="time to the event or to censoring")]
    event: Annotated[str, Widget("series", depends_on="data", help="1 if the event happened, 0 if censored")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="regressors (no constant: the baseline hazard absorbs it)")]
    data: Annotated[str, Widget("object", source="Dataset", help="one row per subject")] = "data"
    ties: Annotated[Literal["breslow", "efron"], Widget("choice", help="how events at the same time are handled")] = "breslow"
    strata: Annotated[str, Widget("level", depends_on="data", advanced=True, help="a baseline hazard for each stratum")] = ""
    entry: Annotated[str, Widget("series", depends_on="data", advanced=True, help="entry time (left truncation): at risk only after it; empty: from 0")] = ""
    cov: Annotated[Literal["hessian", "robust", "cluster"], Widget("choice", advanced=True, help="standard errors from the inverse Hessian, robust, or clustered")] = "hessian"
    cluster: Annotated[str, Widget("level", depends_on="data", advanced=True, help="the clusters, with clustered standard errors")] = ""
    name: str = "cox"
    id: Annotated[str, Widget("level", depends_on="data", advanced=True, help="time-varying covariates: the subject, with a row per spell "
                                                                              "(entry time its start, duration its end); empty: a row per subject")] = ""

    def validate(self, session: Session) -> list[str]:
        if self.cov == "cluster" and not self.cluster:
            return ["clustered standard errors need the clusters"]
        if self.id and not self.entry:
            return ["spells of a subject (time-varying covariates) need the entry time: each spell's start"]
        return []

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"duration": self.duration, "event": self.event, "regressors": _names(self.regressors)}
        for key in ("entry", "strata"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.ties != "breslow":
            out["ties"] = self.ties
        if self.cov != "hessian":
            out["cov"] = self.cov
        if self.cov == "cluster":
            out["cluster"] = self.cluster
        if self.id:
            out["id"] = self.id
        return out


_SPELLS_EXAMPLE = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, cox_ph

        rng = np.random.default_rng(0)      # 300 spells of unemployment in weeks, a quarter censored
        age, trained = rng.normal(40, 10, 300), (rng.random(300) < 0.5) * 1.0
        weeks = np.ceil(rng.weibull(1.3, 300) * 20 * np.exp(0.02 * (age - 40) - 0.4 * trained))
        censor = rng.uniform(10, 60, 300)
        spells = Dataset.from_frame(pd.DataFrame({"id": range(300), "weeks": np.minimum(weeks, np.ceil(censor)),
                                                  "found": (weeks <= censor) * 1.0, "age": age, "trained": trained}),
                                    entity=["id"])
"""


def _profiles(text: str) -> dict[str, list[float]]:
    """"age: 40 60; trained: 0 1" as {"age": [40.0, 60.0], "trained": [0.0, 1.0]}."""
    out: dict[str, list[float]] = {}
    for key, value in _pairs(text.replace(";", ",")).items():
        try:
            out[key] = [float(v) for v in value.split()]
        except ValueError:
            raise SpecificationError(f"profile values are numbers separated by spaces, e.g. age: 40 60; not {value!r}") from None
        if not out[key]:
            raise SpecificationError(f"no values for {key}")
    return out


@command(menu="Estimate/Cox survival curves...")
@dataclass(frozen=True)
class CoxCurves(Command):
    """Survival curves after Cox's model at chosen values of the regressors, with pointwise intervals.

    Cox's model leaves the baseline hazard unspecified, but Breslow's estimate of it gives the survival curve of a
    subject with any regressor values: S(t | x) = exp(-H0(t) exp(x'beta)). List the values to compare under Profiles,
    e.g. age: 40 60; trained: 0 1 for every combination (four curves); regressors not listed are held at their sample
    means, and an empty list gives the curve at the means. The intervals are pointwise, from the delta method over the
    coefficients and the baseline hazard (Tsiatis' variance), on the chosen scale. With strata there is a curve for
    each profile in each stratum. The summary gives each profile's median survival with its interval.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _SPELLS_EXAMPLE + """
        cox = cox_ph(spells, "weeks", "found", ["age", "trained"])
        curves = cox.survival_curves(at={"age": [30, 50], "trained": [0, 1]})
        print(curves.summary())             # median weeks to a job at each profile
        curves.plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each profile's regressor values and median survival with its interval"),
        ("Graph", "the survival curves with their intervals, as steps"),
        ("Curves", "at each event time: H(t | x), S(t | x), their standard errors and the interval"),
    )
    topics: ClassVar[tuple[str, ...]] = ("survival-analysis",)

    fit: Annotated[str, Widget("object", source="FittedCoxPH", help="a Cox model")]
    at: Annotated[str, Widget("text", help="values to compare, e.g. age: 40 60; trained: 0 1 (every combination); others at their means; "
                                           "empty: the means")] = ""
    interval: Annotated[Literal["log-log", "log", "plain"], Widget("choice", advanced=True, help="the scale of the pointwise intervals")] = "log-log"
    name: str = "curves"

    def validate(self, session: Session) -> list[str]:
        try:
            self._profiles()
        except SpecificationError as exc:
            return [f"profiles: {exc}"]
        return []

    def _profiles(self) -> dict[str, list[float]] | None:
        return _profiles(self.at) if self.at.strip() else None

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self._profiles():
            extra["at"] = self._profiles()
        if self.interval != "log-log":
            extra["interval"] = self.interval
        return make_call("pymetrix:cox_survival_curves", output=self.name, recorded_by=self.command_id, fit=Ref(self.fit), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Parametric survival (duration model)...")
@dataclass(frozen=True)
class FitDurationModel(_Call):
    """A parametric duration model: exponential, Weibull, log-normal or log-logistic regression of the time to an event.

    The duration's distribution is given a shape, unlike Cox's model, which makes predictions of median and mean
    durations and of the hazard itself possible. In the accelerated failure time form, log T = x'beta + sigma e:
    exp(coefficient) multiplies the expected time to the event (above 1: longer). The Weibull and the exponential are
    also proportional-hazards models, whose exp(coefficient) is a hazard ratio, as in Cox's model; the Weibull's
    shape says whether the hazard rises (above 1) or falls with time, the exponential's is fixed at 1 (a constant
    hazard). The log-normal and log-logistic allow hazards that rise and then fall. Censored subjects add the
    probability of surviving past their censoring time; an entry time handles subjects observed only after some time
    at risk (delayed entry). Estimated by maximum likelihood; compare distributions by AIC.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _SPELLS_EXAMPLE.replace("cox_ph", "duration_model") + """
        fit = duration_model(spells, "weeks", "found", ["age", "trained"], dist="weibull")
        print(fit.summary())                # AFT: exp(coefficient) multiplies the time to a job
        print(fit.ancillary())              # sigma and the Weibull shape 1/sigma
        ph = duration_model(spells, "weeks", "found", ["age", "trained"], dist="weibull", form="ph")
        print(ph.hazard_ratios())
        print(fit.predict(what="median").head())
        fit.curves(at={"trained": [0, 1]}).plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "coefficients with standard errors, the log likelihood and AIC"),
        ("Graph", "survival and hazard at the means of the regressors, with intervals"),
        ("Scale and shape", "sigma and the shape 1/sigma with standard errors"),
        ("Hazard ratios or Time ratios", "exp(coefficient) with 95% intervals"),
    )
    topics: ClassVar[tuple[str, ...]] = ("survival-analysis",)
    call_id: ClassVar[str] = "pymetrix:duration_model"

    duration: Annotated[str, Widget("series", depends_on="data", help="time to the event or to censoring (positive)")]
    event: Annotated[str, Widget("series", depends_on="data", help="1 if the event happened, 0 if censored")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="regressors (a constant is added)")] = ""
    data: Annotated[str, Widget("object", source="Dataset", help="one row per subject")] = "data"
    dist: Annotated[Literal["weibull", "exponential", "lognormal", "loglogistic"], Widget("choice", help="the distribution of the duration")] = "weibull"
    form: Annotated[Literal["aft", "ph"], Widget("choice", help="accelerated failure time, or proportional hazards (Weibull and exponential only)")] = "aft"
    entry: Annotated[str, Widget("series", depends_on="data", advanced=True, help="entry time (delayed entry): at risk only after it; empty: from 0")] = ""
    name: str = "duration"

    def validate(self, session: Session) -> list[str]:
        if self.form == "ph" and self.dist not in ("weibull", "exponential"):
            return ["the proportional-hazards form is for the Weibull and exponential models"]
        return []

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"duration": self.duration, "event": self.event}
        if _names(self.regressors):
            out["regressors"] = _names(self.regressors)
        out["dist"] = self.dist
        if self.form != "aft":
            out["form"] = self.form
        if self.entry:
            out["entry"] = self.entry
        return out


@command(menu="Estimate/Competing risks (cumulative incidence)...")
@dataclass(frozen=True)
class FitCumulativeIncidence(_Call):
    """Cumulative incidence of competing risks: the probability of each kind of event by each time.

    When subjects can leave for several reasons (a job or a training scheme; default or prepayment), one minus the
    Kaplan-Meier curve of one cause, treating the others as censored, overstates that cause's probability: those who
    left for another reason can no longer have it. The Aalen-Johansen estimate of each cause's cumulative incidence
    accounts for that: at each time, the share of those at risk failing from the cause, times the probability of not
    having failed from any cause before. The causes' incidences and the survival from every cause add to one. The
    event series codes the cause: 0 for censored, 1, 2, ... for the causes. Standard errors are the delta-method
    (Greenwood-type) ones; intervals pointwise on the log(-log) scale.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, cumulative_incidence

        rng = np.random.default_rng(0)      # 400 spells ending in a job (1), a training scheme (2) or censored (0)
        job, scheme, censor = rng.exponential(30, 400), rng.exponential(60, 400), rng.uniform(10, 80, 400)
        weeks = np.ceil(np.minimum.reduce([job, scheme, censor]))
        exit_ = np.where(censor < np.minimum(job, scheme), 0, np.where(job < scheme, 1, 2))
        spells = Dataset.from_frame(pd.DataFrame({"id": range(400), "weeks": weeks, "exit": exit_,
                                                  "region": rng.integers(0, 2, 400)}), entity=["id"])
        cif = cumulative_incidence(spells, "weeks", "exit", group="region")
        print(cif.summary())                # each cause's incidence by the last time, with its interval
        cif.plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "for each cause (and group): events and the cumulative incidence by the last time, with its interval"),
        ("Graph", "the cumulative incidence curves with their intervals, as steps"),
        ("Incidence table", "at each event time: at risk, events, survival from every cause, each cause's incidence"),
    )
    topics: ClassVar[tuple[str, ...]] = ("survival-analysis",)
    call_id: ClassVar[str] = "pymetrix:cumulative_incidence"

    duration: Annotated[str, Widget("series", depends_on="data", help="time to the event or to censoring")]
    event: Annotated[str, Widget("series", depends_on="data", help="the cause: 0 censored, 1, 2, ... for each cause")]
    data: Annotated[str, Widget("object", source="Dataset", help="one row per subject")] = "data"
    group: Annotated[str, Widget("level", depends_on="data", help="curves for each value; empty: one set")] = ""
    entry: Annotated[str, Widget("series", depends_on="data", advanced=True, help="entry time (left truncation): at risk only after it; empty: from 0")] = ""
    name: str = "cif"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"duration": self.duration, "event": self.event}
        for key in ("group", "entry"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        return out
