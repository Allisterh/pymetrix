"""The four-sector framework example's reference files hold together (docs/design/macro-frameworks.md): its
standard-library checker recomputes every identity from the levels, for the baseline, the export stress and the
nonbank-substitution closure, without pymetrix or the files' own residual tables."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "four-sector-framework"


def test_the_reference_files_pass_the_independent_checker():
    run = subprocess.run([sys.executable, "-I", str(EXAMPLE / "verify.py")], capture_output=True, text=True,
                         timeout=60, check=False)
    assert run.returncode == 0, run.stderr
    assert "baseline passed" in run.stdout and "stress passed" in run.stdout
    assert "Substitution file verified" in run.stdout and "-4.882521353" in run.stdout
