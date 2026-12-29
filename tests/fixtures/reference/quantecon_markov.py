"""The reference values in quantecon_markov.json: QuantEcon.py's Markov-chain tools (BSD-3; not a pymetrix dependency).

    pip install quantecon
    python tests/fixtures/reference/quantecon_markov.py > tests/fixtures/reference/quantecon_markov.json

Records, for the inputs written here: ``quantecon.markov.tauchen`` and ``rouwenhorst`` (matrix and grid; QuantEcon's
``mu`` is the AR(1)'s intercept, pymetrix's ``mean`` the unconditional mean, mu / (1 - rho)); ``MarkovChain``'s
stationary distributions, communication and recurrent classes, irreducibility, aperiodicity and period, for the
finite Markov chains lecture's examples and random sparse chains; and ``estimate_mc`` on a sequence of states.
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import quantecon as qe

AR1 = [(7, 0.9, 0.1, 0.0), (5, 0.5, 1.0, 0.3), (11, 0.99, 0.02, 0.0), (9, -0.6, 0.5, 1.0)]
CHAINS = {
    "hamilton": [[0.971, 0.029, 0.0], [0.145, 0.778, 0.077], [0.0, 0.508, 0.492]],
    "two_state": [[0.4, 0.6], [0.2, 0.8]],
    "poor_middle_rich": [[0.9, 0.1, 0.0], [0.4, 0.4, 0.2], [0.1, 0.1, 0.8]],
    "poor_stay_poor": [[1.0, 0.0, 0.0], [0.1, 0.8, 0.1], [0.0, 0.2, 0.8]],
    "cycle": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    "walk": [[0.0, 1.0, 0.0, 0.0], [0.5, 0.0, 0.5, 0.0], [0.0, 0.5, 0.0, 0.5], [0.0, 0.0, 1.0, 0.0]],
    "two_closed": [[0.5, 0.5, 0, 0, 0], [0.3, 0.7, 0, 0, 0], [0.2, 0, 0.5, 0.3, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0.4, 0.6]],
}


def _sparse_chains() -> dict[str, list[list[float]]]:
    rng = np.random.default_rng(0)
    out = {}
    for k in range(4):
        M = rng.dirichlet(np.full(6, 0.3), size=6)
        M[M < 0.05] = 0.0
        M /= M.sum(axis=1, keepdims=True)
        out[f"sparse_{k}"] = M.tolist()
    return out


def _chain(P: list[list[float]]) -> dict:
    mc = qe.MarkovChain(np.array(P, dtype=float))
    return {"P": P, "stationary": mc.stationary_distributions.tolist(),
            "communication_classes": sorted(sorted(int(i) for i in c) for c in mc.communication_classes_indices),
            "recurrent_classes": sorted(sorted(int(i) for i in c) for c in mc.recurrent_classes_indices),
            "is_irreducible": bool(mc.is_irreducible), "is_aperiodic": bool(mc.is_aperiodic),
            "period": int(mc.period) if mc.is_irreducible else None}


def main() -> None:
    warnings.filterwarnings("ignore", message="The API of rouwenhorst has changed")  # QuantEcon.py's note on its new order
    discretised = []
    for n, rho, sigma, mu in AR1:
        t, r = qe.markov.tauchen(n, rho, sigma, mu=mu), qe.markov.rouwenhorst(n, rho, sigma, mu=mu)
        discretised.append({"n": n, "rho": rho, "sigma": sigma, "mu": mu,
                            "tauchen": {"P": t.P.tolist(), "grid": t.state_values.tolist()},
                            "rouwenhorst": {"P": r.P.tolist(), "grid": r.state_values.tolist()}})
    sequence = np.random.default_rng(1).integers(0, 3, 500)
    est = qe.estimate_mc(sequence)
    out = {"name": "QuantEcon.py's Markov-chain tools",
           "source": f"QuantEcon.py {qe.__version__}, NumPy {np.__version__}: quantecon.markov.tauchen (n_std=3), rouwenhorst, "
                     "MarkovChain, estimate_mc",
           "discretised": discretised,
           "chains": {name: _chain(P) for name, P in {**CHAINS, **_sparse_chains()}.items()},
           "estimate_mc": {"sequence": sequence.tolist(), "states": [int(s) for s in est.state_values], "P": est.P.tolist()}}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
