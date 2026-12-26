"""Replication: Smets and Wouters (2007) against Dynare 6.0 (examples/replications/smets_wouters_2007.ipynb).

The model, data and mode files are Johannes Pfeifer's Dynare replication (GPL), which may not be kept here: the
notebook downloads them into ~/.cache/pymetrix/replications/sw2007/, and this test reads them from there, never from
the network, and is skipped when they are absent. Dynare's numbers are recorded in tests/fixtures/dynare-sw2007.json.
The log posterior at the replication files' mode against Dynare's three printed decimals (6e-4), and at Dynare's own
mode against its full-precision value (1e-6). packages/pymetrix-macro/tests/test_dynare_sw2007.py checks much more.
"""

import json
from pathlib import Path

import pytest

from _replications import gallery

FOLDER = gallery.CACHE / "sw2007"
FILES = ("Smets_Wouters_2007.mod", "usmodel_data.mat", "usmodel_mode.mat")
REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "dynare-sw2007.json").read_text(encoding="utf-8"))


@pytest.mark.reference("read_mod", ref="Dynare 6.0 (recorded), Smets-Wouters 2007",
                       what="the log posterior at the replication files' mode and at Dynare's mode",
                       tol="6e-4 (Dynare's three printed decimals); 1e-6")
def test_the_log_posterior():
    if not all((FOLDER / name).is_file() for name in FILES):
        pytest.skip("the Smets-Wouters files (GPL) are not kept here: run examples/replications/smets_wouters_2007.ipynb "
                    "once to fetch them into ~/.cache/pymetrix/replications/sw2007")
    from pymetrix import read_mod

    sw = read_mod(FOLDER / "Smets_Wouters_2007.mod")
    at, mode = REFERENCE["at_published_mode"], REFERENCE["mode"]
    assert sw.log_posterior(at["posterior_mode"]) == pytest.approx(at["log_posterior_at_mode"], abs=6e-4)
    assert sw.log_posterior(mode["posterior_mode"]) == pytest.approx(mode["log_posterior_at_mode"], abs=1e-6)
