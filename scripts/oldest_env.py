"""Build a local copy of CI's "oldest supported versions" environment: Python 3.11 with every dependency at the floor
pinned in .github/oldest-supported.txt, installed exactly as that job installs it (tests.yml, job ``oldest``).

    python scripts/oldest_env.py                          # builds .venv-oldest with python3.11 from PATH
    python scripts/oldest_env.py --python /usr/bin/python3.11 --venv ~/envs/pymetrix-oldest --recreate
    .venv-oldest/bin/python -m pytest -n 2 tests/test_ols.py     # then run tests with it (Scripts\\python on Windows)

Why not add the old versions to an everyday environment: the pins only work together. statsmodels 0.14.0-0.14.4 do
not import with the newest SciPy, so "pip install statsmodels==0.14.0" into a current environment fails where CI
passes; the constraints file pins NumPy, SciPy, pandas and statsmodels to versions that were released together.

pymetrix and its plugins are installed editable from this checkout, so the environment tests the working tree. The
first build downloads a few hundred megabytes (PySide6 above all); later runs with --recreate reuse pip's cache.
Uses only the standard library, so any Python can run it; the environment itself gets the --python interpreter.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ROOT / ".github" / "oldest-supported.txt"
# what CI's oldest job installs editable, besides pymetrix itself with [all]; tests/test_packaging.py checks that the
# workflow's install line names the same packages
PLUGINS = ("pymetrix-finance", "pymetrix-labbook", "pymetrix-guide", "pymetrix-assistant", "pymetrix-timeseriesdesk",
           "pymetrix-seasonal", "pymetrix-eviews", "pymetrix-fiscal", "pymetrix-macro", "pymetrix-r",
           "pymetrix-text", "pymetrix-official-stats")
TEST_TOOLS = ("pytest>=9.0.3", "pytest-xdist>=3.5")


def install_arguments() -> list[str]:
    """pip's arguments for CI's oldest job: pymetrix[all] and the plugins editable, the test tools, the constraints."""
    args = ["install", "-e", f"{ROOT}[all]"]
    for plugin in PLUGINS:
        args += ["-e", str(ROOT / "packages" / plugin)]
    return [*args, *TEST_TOOLS, "-c", str(CONSTRAINTS)]


def environment_python(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--python", default="python3.11", help="the interpreter for the environment (default python3.11, as CI)")
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-oldest", help="where to build it (default .venv-oldest)")
    parser.add_argument("--recreate", action="store_true", help="delete an existing environment there first")
    options = parser.parse_args(argv)

    interpreter = shutil.which(options.python) or options.python
    try:
        version = subprocess.run([interpreter, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                                 capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        print(f"cannot run {options.python}: install Python 3.11 or name it with --python", file=sys.stderr)
        return 2
    if version != "3.11":
        print(f"note: {options.python} is Python {version}; CI's oldest job runs 3.11, and some pins (NumPy 1.26, "
              "SciPy 1.11) have no wheels for newer Pythons", file=sys.stderr)

    folder = options.venv.expanduser().resolve()
    if folder.exists() and options.recreate:
        shutil.rmtree(folder)
    python = environment_python(folder)
    if not python.exists():
        print(f"creating {folder} with Python {version}")
        subprocess.run([interpreter, "-m", "venv", str(folder)], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(python), "-m", "pip", *install_arguments()], check=True)
    subprocess.run([str(python), "-c", "import numpy, scipy, pandas, statsmodels, pymetrix; "
                    "print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__, "
                    "'| statsmodels', statsmodels.__version__, '| pymetrix', pymetrix.__version__)"], check=True)
    print(f"ready: {python} -m pytest -n 2 <test files>  (with QT_QPA_PLATFORM=offscreen for window tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
