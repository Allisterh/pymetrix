"""Dialogs on a fitted equation: the Shapley decomposition of its R-squared, and the bootstrap stability of a lasso's
selection (Estimate menu; the equation window's Next menu)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from ..errors import SpecificationError
from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session


def _names(text: str) -> list[str]:
    """Names separated by commas (a name may itself hold commas inside brackets, as dlog(y) or C(region))."""
    out, depth, cur = [], 0, ""
    for ch in str(text or ""):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [n for n in out if n]


def parse_groups(text: str) -> dict[str, tuple[str, ...]]:
    """``"prices: p, p[-1]; activity: y, u"`` as {"prices": ("p", "p[-1]"), "activity": ("y", "u")}."""
    groups: dict[str, tuple[str, ...]] = {}
    for part in str(text or "").split(";"):
        if not part.strip():
            continue
        name, colon, members = part.partition(":")
        if not colon or not name.strip() or not _names(members):
            raise SpecificationError(f"a group is a name, a colon and its regressors (prices: p, p[-1]); got {part.strip()!r}")
        if name.strip() in groups:
            raise SpecificationError(f"group {name.strip()!r} is given twice")
        groups[name.strip()] = tuple(_names(members))
    return groups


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


@command(menu="Estimate/Shapley R-squared...")
@dataclass(frozen=True)
class ShapleyDecomposition(_Call):
    """Shapley R-squared: how much of an equation's R-squared each regressor, or group of regressors, accounts for.

    Correlated regressors share the explained variance, so a regressor's own gain in R-squared depends on what is
    already in the equation. The Shapley decomposition (Lindeman, Merenda and Gold's LMG) averages each group's gain
    over every order in which the groups could be added, so the result does not depend on the order the regressors are
    written in, and the contributions add up to the R-squared. Controls are held in every regression (the constant and
    absorbed fixed effects always are); their own R-squared is a line of its own, so the table still adds up.

    Every subset of groups is fitted: 2^p regressions, at most 15 groups. Beyond that put regressors together in groups,
    or give Draws to estimate the contributions from that many random orderings, with Monte Carlo standard errors.
    For equations estimated by least squares, weighted or not. It decomposes explained variance; it says nothing about
    causal effects.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, shapley_r2

        data = Dataset.example("mroz")
        fit = Equation("hours ~ age + educ + exper + expersq + kidslt6 + kidsge6 + huswage").fit(data)
        print(shapley_r2(fit).summary())                       # each regressor's contribution and share
        shapley_r2(fit, groups={"experience": ["exper", "expersq"], "children": ["kidslt6", "kidsge6"]},
                   controls=["age"]).contributions             # groups; age held in every regression
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "by group: its contribution to R-squared, its share, its R-squared alone and its gain when added last; the "
                    "controls' own line, and the R-squared they add up to"),
        ("Graph", "the contributions, largest first"),
        ("Decomposition", "the same by group, with the regressors in each"),
    )
    topics: ClassVar[tuple[str, ...]] = ("shapley-r2", "least-squares")
    call_id: ClassVar[str] = "pymetrix:shapley_r2"

    fit: Annotated[str, Widget("object", source="FittedEquation", help="an equation estimated by least squares (OLS, or WLS with weights)")]
    groups: Annotated[str, Widget("text", help="groups as name: regressors, separated by semicolons (prices: p, p[-1]; activity: y, u); "
                                               "empty: each regressor on its own")] = ""
    controls: Annotated[str, Widget("text", help="regressors held in every regression, separated by commas (e.g. C(region)); "
                                                 "empty: none besides the constant and fixed effects")] = ""
    draws: Annotated[int, Widget("number", min=0, max=1_000_000, step=500, advanced=True,
                                 help="0: exact, over every subset (at most 15 groups); otherwise random orderings to estimate it from")] = 0
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="seed of the random orderings (with draws)")] = 0
    name: str = "shapley"

    def validate(self, session: Session) -> list[str]:
        if self.fit not in session.objects:
            return [f"no result named {self.fit!r}"]
        try:
            parse_groups(self.groups)
        except ValueError as exc:
            return [str(exc)]
        return []

    def _arguments(self) -> dict[str, Any]:
        from ..codec import Ref

        out: dict[str, Any] = {"fit": Ref(self.fit)}
        if self.groups.strip():
            out["groups"] = parse_groups(self.groups)
        if _names(self.controls):
            out["controls"] = tuple(_names(self.controls))
        if self.draws:
            out["draws"] = int(self.draws)
            if self.seed:
                out["seed"] = int(self.seed)
        return out


@command(menu="Estimate/Selection stability...")
@dataclass(frozen=True)
class LassoStability(_Call):
    """Selection stability: how often a lasso or elastic net keeps each regressor when the data are drawn again.

    Among correlated regressors the lasso keeps one and drops the rest somewhat arbitrarily, and the penalty chosen by
    cross-validation can move a lot with small changes in the data. This refits the equation on bootstrap samples
    (Draws of them): the observations drawn with replacement, or blocks of consecutive periods for time series. In
    each the penalty is chosen again by cross-validation (Folds random folds, or expanding windows), and least
    squares is re-estimated on the regressors the lasso kept there (post-lasso OLS). Controls are kept in every model
    and not penalised.

    The summary gives each regressor's selection frequency, the distribution of its coefficient over the draws (zero
    when dropped) and its mean when kept, and the distribution of the post-lasso adjusted R-squared, as Byrne,
    Goodhead, McMahon and Parle (2023) report it: an elastic net with l1_ratio 0.99, 10-fold cross-validation, 500
    draws. Tick Scale the outcome to penalise as R's glmnet does (it matters for an elastic net, not the lasso).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, ElasticNet, Equation, selection_stability

        data = Dataset.example("mroz")
        eq = Equation("hours ~ age + educ + kidslt6 + kidsge6 + huseduc + husage + huswage + motheduc + fatheduc + exper + expersq")
        st = selection_stability(eq, data, method=ElasticNet(l1_ratio=0.99), controls=["age", "educ"], draws=20, seed=1)
        print(st.summary())          # selection frequency and coefficients by regressor
        st.adj_r2_table()            # post-lasso OLS adjusted R-squared over the draws
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "by regressor: selection frequency, the coefficient's mean, standard deviation and quantiles over the draws, its "
                    "mean when kept, and the full sample's"),
        ("Graph", "selection frequencies, and the post-lasso adjusted R-squared over the draws"),
        ("Draws", "the post-lasso adjusted R-squared, the number kept and the penalty over the draws"),
        ("Each draw", "each draw's penalty, regressors kept, adjusted R-squared and coefficients"),
        ("Bootstrap", "how the draws were made: the procedure, the draws used, the seed"),
    )
    topics: ClassVar[tuple[str, ...]] = ("selection-stability", "forecast-workflow")
    call_id: ClassVar[str] = "pymetrix:selection_stability"

    fit: Annotated[str, Widget("object", source="FittedEquation", help="an equation estimated by Lasso or Elastic net")]
    controls: Annotated[str, Widget("text", help="regressors kept in every model, unpenalised, separated by commas; empty: none")] = ""
    draws: Annotated[int, Widget("number", min=1, max=100_000, step=100, help="bootstrap samples")] = 500
    folds: Annotated[int, Widget("number", min=2, max=50, help="cross-validation folds in each draw")] = 10
    cv: Annotated[Literal["kfold", "time_series"], Widget("choice", label="Cross-validation",
                                                          help="kfold: random folds; time_series: expanding windows, each validated on later rows")] = "kfold"
    name: str = "stability"
    rule: Annotated[Literal["min", "1se"], Widget("choice", advanced=True,
                                                  help="min: the penalty with the smallest cross-validated error; 1se: the largest within "
                                                       "one standard error of it")] = "min"
    scale_outcome: Annotated[bool, Widget("checkbox", advanced=True, label="Scale the outcome (as glmnet)",
                                          help="divide the outcome by its standard deviation in each fit before penalising, as R's glmnet")] = False
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap",
                                        help="0: single observations drawn; otherwise blocks of this many consecutive rows (time series)")] = 0
    block_type: Annotated[Literal["moving", "stationary"], Widget("choice", advanced=True, group="Bootstrap",
                                                                  help="moving blocks of a fixed length, or stationary blocks of random length")] = "moving"
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Bootstrap", help="seed of the draws and the folds")] = 0
    workers: Annotated[int, Widget("number", min=1, max=256, advanced=True, group="Bootstrap",
                                   help="processes for the draws: 1 in this one; the numbers are the same with any")] = 1

    def validate(self, session: Session) -> list[str]:
        fit = session.objects.get(self.fit)
        if fit is None:
            return [f"no result named {self.fit!r}"]
        label = type(getattr(fit, "method", None)).__name__
        if label not in ("Lasso", "ElasticNet"):
            return [f"{self.fit} is not estimated by Lasso or Elastic net"]
        return []

    def _arguments(self) -> dict[str, Any]:
        from ..bootstrap import Bootstrap
        from ..codec import Ref

        out: dict[str, Any] = {"model": Ref(self.fit)}
        if _names(self.controls):
            out["controls"] = tuple(_names(self.controls))
        for key, default in (("draws", 500), ("folds", 10), ("cv", "kfold"), ("rule", "min"), ("scale_outcome", False)):
            if getattr(self, key) != default:
                out[key] = getattr(self, key)
        if self.block_length:
            out["bootstrap"] = Bootstrap("pairs", block_length=int(self.block_length), block_type=self.block_type)
        if self.seed:
            out["seed"] = int(self.seed)
        if self.workers > 1:
            out["workers"] = int(self.workers)
        return out
