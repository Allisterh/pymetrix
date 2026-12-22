"""How tests/fixtures/projects/gar_dialog_a30.pymx and gar_call_a30.pymx were made: saved by pymetrix 0.1.0a30 (from
PyPI, in a virtual environment of its own), the last release with growth at risk, as

    pip install pymetrix==0.1.0a30
    python tests/fixtures/projects/make_gar_a30.py tests/fixtures/projects

Two projects on the bundled sample_macro data: one with the Growth at risk dialog's step (pymetrix:fit_growth_at_risk),
one with a recorded growth_at_risk call (pymetrix:growth_at_risk, as the API records it) and typed code using its
result; each has steps before and after that do not need it. The dialog's project also holds the pickled result of the
growth-at-risk step (results/3.pkl), as a30 saved it (tests/test_release_gates_a31_qna_old.py)."""
import sys
from pathlib import Path

import pymetrix
from pymetrix.commands import FitEquation, GenerateSeries, LoadExample, Session, save_project
from pymetrix.calls import make_call
from pymetrix.codec import Ref
from pymetrix.commands.registry import COMMAND_IDS

assert pymetrix.__version__ == "0.1.0a30", pymetrix.__version__
out = Path(sys.argv[1])
FitGrowthAtRisk = COMMAND_IDS["pymetrix:fit_growth_at_risk"].cls


def _start() -> Session:
    s = Session()
    s.run(LoadExample("sample_macro"))
    s.run(GenerateSeries("dly", "400*dlog(y)", keep_updated=False))
    s.run(GenerateSeries("dli", "400*dlog(i)", keep_updated=False))
    return s


s = _start()
s.run(FitGrowthAtRisk("dly", "dly, dli", horizons="1, 4", name="gar"))
s.run(FitEquation("dly ~ dli", name="fit"))
save_project(s, out / "gar_dialog_a30.pymx")
print(s.script())

s = _start()
s.run(make_call("pymetrix:growth_at_risk", output="gar", data=Ref("data"), growth="dly", regressors=["dly", "dli"], horizons=[1, 4]))
s.run_code("risk = gar.at_risk()")
s.run(FitEquation("dly ~ dli", name="fit"))
save_project(s, out / "gar_call_a30.pymx")
print(s.script())
