"""Multi-target conditional paths on a small QPM-like model: imported inflation and a reserve glide held together.

A synthetic quarterly model (output gap, inflation, imported inflation, reserves, the policy rate) with a nonzero
steady state (inflation 3, the policy rate 5, reserves 10) is solved from a dated state off that steady state (the
data's 2024Q4), four ways:

1. the free rule: no holds;
2. imported inflation held on a path for 2025, by its own (anticipated) shock;
3. reserves held on a glide path to 2026Q2, by the reserve shock;
4. both together, each held variable with the free shock it may use (``free_for``), and a named surprise
   (``unanticipated``) to inflation in 2025Q2 on top.

It prints the realised paths, the implied shocks, where the starting state came from and the plan's rank diagnostics.
Then it freezes the implied shocks of the plan with both holds (a dated, labelled ``Dataset``), releases the holds and
replays the frozen shocks as fixed inputs with the same timing: the conditioned path comes back. The numbers are
checked against an independent stacked solve in tests/test_plans_conditional_paths.py.

What the caller owns, and pymetrix does not choose:

- the policy rule (here a made-up inflation-forecast rule with smoothing and a reserves term) and every other
  equation;
- the calibration: every parameter and the steady state they imply;
- the judgement: which variables are held, on which paths, by which shocks (``free``, ``free_for``), how costly each
  shock is (``free_sd``), and which shocks are surprises (``unanticipated``);
- which frozen baseline is adopted: the implied shocks are a result to keep, save and replay (or not), not a forecast
  pymetrix vouches for.

Needs pymetrix with ``ModelError.code`` (issue #22) and pymetrix-macro with ``LinearSolution.solve(..., start=)``
(issue #37). Run it from the repository folder:  python examples/conditional_paths.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymetrix import Dataset, Equation, Model, Scenario
from pymetrix.metadata import Role

SHOCKS = ["ey", "epi", "epim", "eres", "ei"]
SPAN = ("2025Q1", "2027Q4")


def model() -> Model:
    """The synthetic model; every parameter is made up."""
    return Model([
        Equation("y = 0.6*y[-1] + 0.2*y[+1] - 0.3*(i - pi[+1] - 2) + ey", name="output_gap"),
        Equation("pi = 0.5*pi[-1] + 0.3*pi[+1] + 0.2*pim + 0.1*y + epi", name="phillips"),
        Equation("pim = 0.7*pim[-1] + 0.3*3 + epim", name="imported_inflation"),
        Equation("res = 0.8*res[-1] + 0.2*10 + 0.5*(i - 5) + eres", name="reserves"),
        Equation("i = 0.7*i[-1] + 0.3*(5 + 1.5*(pi[+1] - 3) + 0.5*y) - 0.1*(res - 10) + ei", name="policy_rule"),
    ], roles={s: Role.SHOCK for s in SHOCKS},
        labels={"y": "Output gap", "pi": "Inflation", "pim": "Imported inflation", "res": "Reserves", "i": "Policy rate",
                "ey": "Demand shock", "epi": "Cost-push shock", "epim": "Imported inflation shock", "eres": "Reserve shock",
                "ei": "Policy shock"})


def data() -> Dataset:
    """The dated starting state: 2024Q4, off the steady state."""
    idx = pd.period_range("2024Q4", periods=1, freq="Q")
    return Dataset.from_frame(pd.DataFrame({"y": [0.5], "pi": [4.0], "pim": [5.0], "res": [12.0], "i": [6.0]}, index=idx))


IMPORTED = {"2025Q1": 4.0, "2025Q2": 3.6, "2025Q3": 3.3, "2025Q4": 3.1}
GLIDE = {q: 12 - 0.5 * (k + 1) for k, q in enumerate(["2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2"])}


def scenarios() -> dict[str, Scenario]:
    return {
        "free rule": Scenario(name="free rule"),
        "imported inflation": Scenario(name="imported inflation", hold={"pim": IMPORTED}, free=["epim"]),
        "reserve glide": Scenario(name="reserve glide", hold={"res": GLIDE}, free=["eres"]),
        "both": Scenario(name="both", hold={"pim": IMPORTED, "res": GLIDE}, free=["epim", "eres"],
                         free_for={"pim": ["epim"], "res": ["eres"]},
                         set={"epi": {"2025Q2": 0.25}}, unanticipated=["epi"]),
    }


def run() -> dict[str, object]:
    m = model()
    solution = m.linearize(m.steady_state(), shocks=SHOCKS).solve()
    return {name: solution.solve(data(), SPAN, sc, start="data") for name, sc in scenarios().items()}


def freeze_and_replay(paths: dict[str, object]) -> tuple[Dataset, object]:
    """The implied shocks of the plan with both holds, frozen as a dated, labelled ``Dataset`` (``write`` saves it,
    ``Dataset.read`` reads it back), and the path they give with the holds released, replayed with the same timing."""
    m = model()
    solution = m.linearize(m.steady_state(), shocks=SHOCKS).solve()
    both = scenarios()["both"]
    frozen = paths["both"].solved().keep(*SHOCKS)
    replay = Scenario(name="replay", set={s: frozen[s] for s in frozen.names}, unanticipated=list(both.unanticipated))
    return frozen, solution.solve(data(), SPAN, replay, start="data")


def main() -> None:
    pd.set_option("display.width", 120)
    paths = run()
    for name, path in paths.items():
        print(f"\n== {name} ==")
        print(path.frame.loc["2025Q1":"2026Q4", ["y", "pi", "pim", "res", "i"]].round(4).to_string())
        resolved = path.provenance.resolved
        print("start:", resolved["start"]["origin"], resolved["start"]["period"])
        if "conditioning" in resolved:
            c = resolved["conditioning"]
            print(f"implied shocks: {path.provenance.spec['implied shocks']}")
            print(f"{c['method']}: rank {c['rank']} of {c['n_conditions']} held values, {c['n_unknowns']} free shock values, "
                  f"condition number {c['condition_number']:.3g}, largest residual {c['residual']:.1e}")
    both = paths["both"]
    print("\nreleased at expiry: epim after 2025Q4", np.abs(both["epim"].loc["2026Q1":]).max(),
          "eres after 2026Q2", np.abs(both["eres"].loc["2026Q3":]).max())
    frozen, replayed = freeze_and_replay(paths)
    names = ["y", "pi", "pim", "res", "i"]
    gap = np.abs(replayed.frame.loc["2025Q1":, names].to_numpy() - both.frame.loc["2025Q1":, names].to_numpy()).max()
    print("\n== frozen implied shocks (the caller's baseline to keep) ==")
    print(frozen.frame.loc["2025Q1":"2026Q2"].round(4).to_string())
    print(f"replayed with the holds released: largest difference from the conditioned path {gap:.1e}")


if __name__ == "__main__":
    main()
