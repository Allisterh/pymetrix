"""The reference values in quantecon_inequality.json: QuantEcon.py's inequality tools (BSD-3; not a pymetrix dependency).

    pip install quantecon
    python tests/fixtures/reference/quantecon_inequality.py > tests/fixtures/reference/quantecon_inequality.json

Records, for the samples written here, ``quantecon.lorenz_curve`` and ``quantecon.gini_coefficient`` (unweighted, so
pymetrix's weighted measures are checked with unit weights and with integer weights against repeated rows), and
``quantecon.shorrocks_index`` for transition matrices of two to seven states.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import quantecon as qe


def _samples() -> dict[str, list[float]]:
    rng = np.random.default_rng(0)
    return {"lognormal": rng.lognormal(0.0, 1.0, 200).tolist(), "pareto": (rng.pareto(2.5, 1000) + 1.0).tolist(),
            "uniform": rng.uniform(0.0, 1.0, 50).tolist(), "small": [1.0, 2.0, 3.0, 4.0, 10.0],
            "ties": [3.0, 1.0, 3.0, 3.0, 7.0, 1.0], "equal": [5.0, 5.0, 5.0], "one_has_all": [0.0, 0.0, 0.0, 12.0]}


def _matrices() -> dict[str, list[list[float]]]:
    rng = np.random.default_rng(1)
    out = {"identity": np.eye(3).tolist(), "equal_rows": np.full((4, 4), 0.25).tolist(),
           "two_state": [[0.9, 0.1], [0.3, 0.7]],
           "poor_middle_rich": [[0.9, 0.1, 0.0], [0.4, 0.4, 0.2], [0.1, 0.1, 0.8]]}
    for m in (5, 7):
        out[f"random_{m}"] = rng.dirichlet(np.ones(m), size=m).tolist()
    return out


def main() -> None:
    samples, matrices = _samples(), _matrices()
    lorenz = {}
    for name, y in samples.items():
        people, income = qe.lorenz_curve(np.array(y))
        lorenz[name] = {"y": y, "people": people.tolist(), "income": income.tolist(),
                        "gini": float(qe.gini_coefficient(np.array(y)))}
    out = {"name": "QuantEcon.py's inequality tools",
           "source": f"QuantEcon.py {qe.__version__}, NumPy {np.__version__}: quantecon.lorenz_curve, gini_coefficient, "
                     "shorrocks_index",
           "samples": lorenz,
           "shorrocks": {name: {"P": P, "index": float(qe.shorrocks_index(np.array(P)))} for name, P in matrices.items()}}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
