"""The plugin in the app: the help topic, the recorded call the dialog writes (``ha:example``), the dialog
(Model > Heterogeneous-agent model...) and the views of the plugin's results. Nothing here imports sequence-jacobian:
it loads when a model is solved."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pymetrix.extension import Command, Widget, add_help_topic, api, command, plugin_context, register_view

from . import PLUGIN

if TYPE_CHECKING:
    from pymetrix.commands import Session

REFERENCES = (
    "Auclert, A., Bardóczy, B., Rognlie, M. and Straub, L. (2021). Using the sequence-space Jacobian to solve and "
    "estimate heterogeneous-agent models. Econometrica 89(5), 2375-2408.",
    "Carroll, C. D. (2006). The method of endogenous gridpoints for solving dynamic stochastic optimization problems. "
    "Economics Letters 91(3), 312-320.",
    "Kaplan, G., Moll, B. and Violante, G. L. (2018). Monetary policy according to HANK. American Economic Review "
    "108(3), 697-743.",
    "Krusell, P. and Smith, A. A. (1998). Income and wealth heterogeneity in the macroeconomy. Journal of Political "
    "Economy 106(5), 867-896.",
    "Young, E. R. (2010). Solving the incomplete markets model with aggregate uncertainty using the Krusell-Smith "
    "algorithm and non-stochastic simulations. Journal of Economic Dynamics and Control 34(1), 36-41.",
)

add_help_topic("heterogeneous-agents", "Heterogeneous-agent models (pymetrix-ha)", """
    In a heterogeneous-agent model households differ in income and wealth, and save against income risk they cannot
    insure, so that who holds wealth changes how the economy responds to a shock. Krusell and Smith (1998) is the
    standard example; HANK models (Kaplan, Moll and Violante 2018) add sticky prices and monetary policy. The
    pymetrix-ha plugin solves such models with sequence-jacobian, the package of Auclert, Bardóczy, Rognlie and
    Straub (2021), and returns pymetrix results. Install it with `pip install "pymetrix[ha]"` (in a clone,
    `pip install -e packages/pymetrix-ha`). It brings numba, which compiles the household routines the first time
    they run in a session (a few seconds).

    **The method.** A model is a set of blocks:
    - *Simple blocks* are aggregate equations, written as a Python function (`K(-1)` for a lag, `r(+1)` for a lead).
    - A *het block* is the household problem, given as one backward step. The endogenous grid method (Carroll 2006)
      iterates it to the steady-state policies. Young's (2010) histogram method then finds the distribution
      over income states and asset points, with no simulation noise.
    - A *solved block* is a few equations solved for their own unknowns (the two-asset model's prices).

    The steady state solves the calibration: unknowns, such as the discount factor, are found to meet targets, such
    as an interest rate. Linearised dynamics use sequence-space Jacobians. Each block's T x T Jacobian is the
    response of an output at each date to an input at each date; the household's comes from the fake-news
    algorithm. Chained along the model, they give the general-equilibrium Jacobians G. G maps any path of a shock
    to every output's path, so an impulse response is a matrix product. A nonlinear perfect-foresight transition
    after an unexpected shock is found by Newton's method on the unknowns' paths, with the steady state's
    Jacobian.

    **In the app:** Model > Heterogeneous-agent model… picks an example (Krusell-Smith, the one-asset or the
    two-asset HANK model of sequence-jacobian's notebooks), changes its calibration (`nA = 100, B = 5`, say), and
    computes the steady state, the impulse responses, consumption's response by channel or by wealth decile, or a
    nonlinear transition. Each is a recorded step (`ha:example`), so the History and the script hold it. Smaller
    grids solve faster: the notebooks' two-asset grids take some seconds per Jacobian.

    **In Python:**
    ```
    from pymetrix_ha.examples import hank_one_asset
    hank = hank_one_asset(nA=200)               # an HAModel: blocks, calibration, steady state, equilibrium, shocks
    ss = hank.steady_state()                    # ss.table(), ss.distribution_summary(), ss.plot()
    lin = hank.linearize(ss)                    # the general-equilibrium Jacobians G
    lin.irf(20).plot()                          # a pymetrix IRF
    lin.decompose("C", "rstar").summary()       # direct and indirect effects of a monetary shock
    lin.distribution_response(shock="rstar").relative_plot()   # consumption by wealth decile
    path = hank.solve(steady=ss)                # the nonlinear transition, a Solution
    ```
    Your own model is `HAModel(blocks, calibration=..., steady_state={"unknowns": ..., "targets": ...},
    equilibrium={"unknowns": [...], "targets": [...]}, shocks={"Z": AR1(rho, sd)})`, with `steady_blocks=` when
    the calibration is solved on other blocks (the HANK notebooks replace the Phillips curve by `w = Z / mu` there).
    Standard blocks: `pymetrix_ha.households` (`one_asset`, `one_asset_labor`, `two_asset`) and
    `pymetrix_ha.standard` (firms, Phillips curves, Taylor rules, fiscal rules, market clearing);
    `households.parameters("one_asset")` and `standard.parameters("taylor_rule")` say what each parameter is.

    **Writing blocks.** sequence-jacobian reads a block's outputs from the text of its last `return` line.
    - Assign each output to a name and return the names on one line (`return r, w, Y`). A returned expression is
      refused when the model is made, with the block named.
    - A block defined in text run by `exec` has no source text to read. Put such blocks in a .py file, or run the
      text with `pymetrix_ha.blocks_from_source(text)`.

    **Decompositions.** At first order consumption's response is the sum, over the household block's inputs (the
    interest rate, the wage, dividends, taxes), of the household Jacobian times each input's general-equilibrium
    path. `lin.decompose` gives these parts: the *direct effect* of a monetary shock is the part through the
    interest rates, the *indirect effects* the parts through income and transfers (Kaplan, Moll and Violante 2018).
    `lin.distribution_response` splits the response by group of households: deciles of steady-state wealth (or of
    one asset), or income states. A group is a fixed set of states, the state at a cut split between groups; its
    response is shown as its contribution to the aggregate and as a percentage of its own steady-state consumption.
    Both add up to the aggregate response from G, to rounding.

    **Results.** The steady state is an `HASteadyState`: a table of the aggregates, the unknowns found and the
    targets' residuals; the distribution of wealth (mean, median, Gini coefficient, the shares of the bottom 50%,
    top 10% and top 1%, the mass at each asset's lowest point), its Lorenz curve, and the policies. Jacobians are
    T x T arrays by output and input. The linearised model is an `HALinear`; its summary gives each response on
    impact, at its largest (and when) and summed. Impulse responses are an `IRF`, as for a DSGE model. Decompositions
    are an `HADecomposition`: parts as stacked bars with the total as a line, and a summary of each part on impact, at
    its largest and summed. Transitions are an `HATransition`, a `Solution` in levels, dated from `start` (labels:
    period 0 is the shock's date); its summary gives each path's steady state and its deviation on impact, at its
    largest and in the last period, with the linear transition's beside a nonlinear one. Every result has
    `provenance` and a Provenance tab. Provenance records:
    - the calibration, and each block with a fingerprint of its source;
    - the grids, their sizes and a hash of their points;
    - every tolerance passed to the library (`HAOptions`: sequence-jacobian 1.0.0's defaults, passed explicitly);
    - the steady state's evaluations and each Newton iteration's error;
    - the library's version, with numba's and NumPy's.
    Nothing is random in these results, so no seed is recorded. The library's printing is kept in provenance, not
    shown.

    **Checks.** The Krusell-Smith example reproduces the numbers sequence-jacobian's Krusell-Smith notebook prints:
    the household Jacobian of consumption on the interest rate (8 digits, with the notebook's grid, `agrid`), the
    firm's Jacobian, and the Newton iterations' errors. The HANK examples reproduce the notebooks' steady states and
    the one-asset model's Newton errors. Every steady state, G, response and transition equals sequence-jacobian
    called directly (to 1e-10), the two-asset model also the example the library ships. Decompositions add up to
    the total response to 1e-10; the distribution's summaries equal direct computation from it.

    **Not yet.** Estimation and model text are later phases (docs/known-gaps.md). The responses are first order in
    aggregate shocks; transitions are nonlinear but perfect foresight; distributional responses are first order.
    """, REFERENCES, ("forward-looking-models",))


# the recorded call the dialog writes ----------------------------------------------------------------------------------

COMPUTE = ("steady_state", "irf", "channels", "groups", "transition")
_STEADY: OrderedDict[tuple[Any, ...], Any] = OrderedDict()  # the last few steady states solved by the dialog's call


def _steady(model: Any, key: tuple[Any, ...]) -> Any:
    """The model's steady state, kept for the next call with the same example, calibration and horizon (the dialog
    often asks for responses of the steady state it just solved); the four most recent are kept."""
    if key in _STEADY:
        _STEADY.move_to_end(key)
        return _STEADY[key]
    ss = model.steady_state()
    _STEADY[key] = ss
    while len(_STEADY) > 4:
        _STEADY.popitem(last=False)
    return ss


@api("ha:example")
def example_result(example: str = "krusell_smith", compute: str = "steady_state", calibration: dict[str, float] | None = None,
                   shock: str = "", rho: float | None = None, sd: float | None = None, periods: int = 20,
                   horizon: int = 300, response: str = "C", by: str = "wealth", groups: int = 10) -> Any:
    """One of the plugin's example models solved: its steady state (``compute="steady_state"``), impulse responses
    (``"irf"``), the response of ``response`` (consumption ``C`` by default) by channel (``"channels"``) or consumption's by group of households
    (``"groups"``), or a nonlinear transition (``"transition"``). ``calibration`` changes the example's values;
    ``shock`` picks one shock (all, for impulse responses, by default), with ``rho`` and ``sd`` for its AR(1)."""
    from pymetrix.errors import SpecificationError

    from .examples import example as make
    from .model import AR1

    if compute not in COMPUTE:
        raise SpecificationError(f"compute is one of {', '.join(COMPUTE)}, not {compute!r}")
    changes = dict(calibration or {})
    model = make(example, horizon=int(horizon), **changes)
    if shock:
        if shock not in model.shocks:
            raise SpecificationError(f"{example} has no shock {shock!r}; its shocks are {', '.join(model.shocks)}")
        base = model.shocks[shock]
        model.shocks = {shock: AR1(base.rho if rho is None else float(rho), base.sd if sd is None else float(sd))}
    key = (example, tuple(sorted(changes.items())), int(horizon))
    ss = _steady(model, key)
    if compute == "steady_state":
        return ss
    if compute == "transition":
        return model.solve(steady=ss)
    lin = model.linearize(ss)
    if compute == "irf":
        return lin.irf(int(periods))
    if compute == "channels":
        return lin.decompose(response, shock or None, int(periods))
    return lin.distribution_response("c", shock or None, by, int(groups), int(periods))


# the dialog -----------------------------------------------------------------------------------------------------------

_EXAMPLE_NAMES = {"Krusell-Smith": "krusell_smith", "One-asset HANK": "hank_one_asset", "Two-asset HANK": "hank_two_asset"}
_COMPUTE_NAMES = {"steady state": "steady_state", "impulse responses": "irf", "response by channel": "channels",
                  "response by group of households": "groups", "nonlinear transition": "transition"}
_BY_NAMES = {"wealth": "wealth", "income": "income", "liquid assets": "b", "illiquid assets": "a"}


def parse_calibration(text: str) -> dict[str, float]:
    """``"nA = 100, B = 5.6"`` as ``{"nA": 100, "B": 5.6}``: whole numbers stay whole (grid sizes)."""
    from pymetrix.errors import SpecificationError

    out: dict[str, float] = {}
    for part in (p.strip() for p in text.replace(";", ",").split(",")):
        if not part:
            continue
        name, eq, value = part.partition("=")
        name, value = name.strip(), value.strip()
        if not eq or not name.isidentifier() or not value:
            raise SpecificationError(f"calibration changes are name = value, separated by commas, not {part!r}")
        try:
            number = float(value)
        except ValueError as exc:
            raise SpecificationError(f"{name}: {value!r} is not a number") from exc
        out[name] = int(number) if number.is_integer() and "." not in value and "e" not in value.lower() else number
    return out


with plugin_context(PLUGIN):  # the module is imported under it already (register()); stated for the reader
    @command(menu="Model/Heterogeneous-agent model...", id="ha:heterogeneous_agent_model")
    @dataclass(frozen=True)
    class HeterogeneousAgentModel(Command):
        """Solve a heterogeneous-agent model: its steady state, impulse responses, decompositions or a transition.

        Pick an example: Krusell and Smith's model, or the one-asset or two-asset HANK model of sequence-jacobian's
        notebooks. Change its calibration as name = value pairs (smaller grids solve faster: nA = 100 for the
        one-asset models; nB, nA and nK for the two-asset model). Then compute the steady state (the aggregates,
        the wealth distribution and the policies), the impulse responses to the example's shocks, an output's
        response split by channel (the direct effect of the interest rate and the indirect effects through income
        and transfers), consumption's response by wealth decile or income state, or the nonlinear transition after
        a shock.

        Responses are first order in the shock, from the sequence-space Jacobians at the steady state; the
        transition is nonlinear but perfect foresight. The dialog keeps the last few steady states it solved, so
        asking for responses after solving the steady state does not solve it again.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("heterogeneous-agents",)
        example: ClassVar[str] = """
            from pymetrix_ha.examples import hank_one_asset

            hank = hank_one_asset(nA=200)
            ss = hank.steady_state()
            lin = hank.linearize(ss)
            lin.decompose("C", "rstar").summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Steady state", "the aggregates, the distribution of wealth, its Lorenz curve and the policies"),
            ("Impulse responses", "every output's response to each shock, as deviations from the steady state"),
            ("Decomposition", "the response's parts (channels or groups of households) as stacked bars, with a summary"),
            ("Transition", "the nonlinear paths in levels, with the linear ones beside them"),
        )

        model: Annotated[Literal["Krusell-Smith", "One-asset HANK", "Two-asset HANK"],
                         Widget("choice", label="Example", help="an example model, as sequence-jacobian's notebooks "
                                                                    "calibrate it")] = "Krusell-Smith"
        compute: Annotated[Literal["steady state", "impulse responses", "response by channel",
                                   "response by group of households", "nonlinear transition"],
                           Widget("choice", label="Compute", help="what to compute from the model")] = "steady state"
        calibration: Annotated[str, Widget("text", label="Calibration changes",
                                           help="name = value pairs, separated by commas, such as nA = 100, B = 5 "
                                                "(empty: the notebook's calibration)")] = ""
        shock: Annotated[str, Widget("text", label="Shock", help="one of the example's shocks (Z; rstar, Z or G for "
                                                                 "HANK); empty: each shock, or the first for a "
                                                                 "decomposition or a transition")] = ""
        persistence: Annotated[float, Widget("number", min=-0.99, max=0.99, step=0.05, label="Persistence (rho)",
                                             help="the shock's AR(1) coefficient, used when a shock is named; 0: "
                                                  "the example's")] = 0.0
        size: Annotated[float, Widget("number", min=-1.0, max=1.0, step=0.001, label="Shock size",
                                      help="the shock at date 0, used when a shock is named; 0: the example's "
                                           "(a cut of 0.0025 in rstar, 1% for Z and G)")] = 0.0
        periods: Annotated[int, Widget("number", min=1, max=200, label="Horizon",
                                       help="the last horizon shown, in periods after the shock")] = 20
        response: Annotated[str, Widget("text", label="Output", show_if=("compute", ("response by channel",)),
                                      help="the household output to decompose: C for consumption, A for assets")] = "C"
        by: Annotated[Literal["wealth", "income", "liquid assets", "illiquid assets"],
                      Widget("choice", label="Group households by", show_if=("compute", ("response by group of households",)),
                             help="quantiles of wealth or of one asset (two-asset model), or the income states")] = "wealth"
        groups: Annotated[int, Widget("number", min=2, max=100, label="Number of groups",
                                      show_if=("compute", ("response by group of households",)),
                                      help="quantile groups: 10 for deciles, 5 for quintiles")] = 10
        horizon: Annotated[int, Widget("number", min=20, max=1000, advanced=True, label="Sequence length (T)",
                                       help="the length of the sequences: the Jacobians are T by T; longer is "
                                            "slower but leaves persistent responses room to die out")] = 300
        name: str = "ha"

        def validate(self, session: Session) -> list[str]:
            from pymetrix.errors import SpecificationError

            problems = []
            try:
                parse_calibration(self.calibration)
            except SpecificationError as exc:
                problems.append(str(exc))
            if self.periods >= self.horizon:
                problems.append(f"the horizon shown ({self.periods}) must be below the sequence length T ({self.horizon})")
            if self.by in ("liquid assets", "illiquid assets") and self.model != "Two-asset HANK" and \
                    self.compute == "response by group of households":
                problems.append("liquid and illiquid assets are the two-asset model's: group by wealth or income")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            named = bool(self.shock.strip())
            return make_call("ha:example", output=self.name, recorded_by=self.command_id,
                             example=_EXAMPLE_NAMES[self.model], compute=_COMPUTE_NAMES[self.compute],
                             calibration=parse_calibration(self.calibration) or None, shock=self.shock.strip(),
                             rho=float(self.persistence) if named and self.persistence else None,
                             sd=float(self.size) if named and self.size else None, periods=int(self.periods),
                             horizon=int(self.horizon), response=self.response.strip() or "C", by=_BY_NAMES[self.by],
                             groups=int(self.groups))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()


# views ----------------------------------------------------------------------------------------------------------------

def _provenance_view(obj: Any) -> list[Any]:
    """A provenance tab: what made the result, the library and its version, every option passed."""
    from pymetrix.output import Table

    prov = getattr(obj, "provenance", None)
    if prov is None:
        return []
    resolved = dict(prov.resolved or {})
    rows = [["method", str(prov.method.get("type", ""))], ["backend", str(prov.method.get("backend", ""))],
            ["model", str(prov.spec.get("name", ""))], ["horizon T", str(prov.spec.get("horizon", ""))],
            ["calibration", ", ".join(f"{k}={v}" for k, v in (prov.spec.get("calibration") or {}).items())],
            ["blocks", ", ".join(b["name"] for b in prov.spec.get("blocks", []))],
            ["options", ", ".join(f"{k}={v}" for k, v in (resolved.get("options") or {}).items())],
            ["converged", str(prov.converged)], ["warnings", "; ".join(prov.warnings) or "none"],
            ["pymetrix", str(prov.package_version)], ["created", str(prov.created)[:19]]]
    rows += [[k, str(v)] for k, v in resolved.items() if k != "options" and not isinstance(v, (dict, list))]
    return [("Provenance", Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], title="Provenance",
                                 index_name="field"))]


def _steady_views(obj: Any) -> list[Any]:
    from pymetrix.extension import figure_views

    out: list[Any] = [("Summary", obj.table())]
    try:
        obj._het(None)
    except Exception:  # noqa: BLE001 - a model with no households has no distribution
        return [*out, ("Checks", obj.checks()), *_provenance_view(obj)]
    out += [("Distribution", obj.distribution_summary()), *[("Distribution graph", f) for _, f in figure_views(obj.plot)],
            *[("Policies", f) for _, f in figure_views(obj.policy_plot)], ("Checks", obj.checks())]
    return [*out, *_provenance_view(obj)]


def _linear_views(obj: Any) -> list[Any]:
    from pymetrix.extension import figure_views, frame_table

    irf = obj.irf(min(20, obj.T - 1))
    return [("Summary", obj.summary()), ("Responses", irf.table()), *[("Graph", f) for _, f in figure_views(irf.plot)],
            ("Outputs", frame_table(__import__("pandas").DataFrame({"output": obj.outputs}), "The outputs G gives")),
            *_provenance_view(obj)]


def _decomposition_views(obj: Any) -> list[Any]:
    from pymetrix.extension import figure_views

    out: list[Any] = [("Summary", obj.summary()), *figure_views(obj.plot), ("Parts", obj.table())]
    if obj.kind == "group":
        from pymetrix.extension import frame_table

        rel = obj.relative()
        rel.index = [str(h) for h in rel.index]
        out += [*[("By group", f) for _, f in figure_views(obj.relative_plot)],
                ("Relative", frame_table(rel, "Each group's response, % of its own steady state"))]
    return [*out, *_provenance_view(obj)]


def _transition_views(obj: Any) -> list[Any]:
    from pymetrix.extension import figure_views, frame_table
    from pymetrix.output import Table

    out: list[Any] = [("Summary", obj.summary()), *figure_views(obj.plot_paths), ("Paths", frame_table(obj.frame, repr(obj))),
                      ("Deviations", frame_table(obj.deviations().frame, "The paths less the steady state"))]
    if obj.errors:
        names = list(obj.errors[0])
        out.append(("Newton iterations", Table(names, [[e[n] for n in names] for e in obj.errors],
                                               index=[str(i) for i in range(len(obj.errors))], index_name="iteration",
                                               title="Each iteration's largest absolute error in each target")))
    return [*out, *_provenance_view(obj)]


def register_views() -> None:
    """The views of the plugin's results: classes imported only to register them (no sequence-jacobian needed)."""
    from .decompose import HADecomposition
    from .linear import HALinear
    from .nonlinear import HATransition
    from .steady import HASteadyState

    register_view(HATransition, _transition_views, plugin=PLUGIN)  # before Solution's own, which reads model text
    register_view(HASteadyState, _steady_views, plugin=PLUGIN)
    register_view(HALinear, _linear_views, plugin=PLUGIN)
    register_view(HADecomposition, _decomposition_views, plugin=PLUGIN)


register_views()
