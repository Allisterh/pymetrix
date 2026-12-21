"""Test each first-party plugin against the oldest pymetrix on PyPI that its floor allows.

A plugin's ``pymetrix>=X`` is a promise that it works with pymetrix X. The everyday tests cannot check it: they
install the plugin beside this checkout's pymetrix, and pytest's ``pythonpath = ["src"]`` puts this checkout's
source first even in an environment that has an older pymetrix. This script builds each plugin's wheel, installs it
in a fresh environment with the oldest pymetrix release on PyPI that satisfies the floor (what ``pip`` may give a
user), copies the plugin's folder and the core tests' folder (for their shared helpers) to a scratch directory
outside the checkout, and runs the plugin's tests there, without the slow ones.

    python scripts/check_plugin_floors.py                    # every plugin in packages/
    python scripts/check_plugin_floors.py pymetrix-fiscal    # some of them

A plugin whose floor no release on PyPI satisfies yet (it needs the next pymetrix) is reported and skipped. PENDING
names a plugin whose floor is known to be too low until the next pymetrix release: it is tested against that version
instead, and the entry must go when the floor is raised (the script fails while a floor has caught up with it).
Exit status 1 if any plugin's tests fail.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]

# plugin -> (the pymetrix it really needs, why); its floor is raised with that release (docs/releasing.md)
PENDING: dict[str, tuple[str, str]] = {
    "pymetrix-official-stats": ("0.1.0a31", "the QNA round's two-step reconcile uses reconcile(method=\"relative\"), new after 0.1.0a30"),
    "pymetrix-mixedfreq": ("0.1.0a31", "the state-space core uses pymetrix.extension.TimeVaryingSystem (extension API 1.22) "
                                        "and pymetrix.Paths, both new after 0.1.0a30"),
    "pymetrix-eviews": ("0.1.0a31", "a translated for loop sets the value EViews leaves after it, and the script puts that "
                                    "line after the loop's body only from 0.1.0a31"),
    "pymetrix-finance": ("0.1.0a31", "the VaR backtests use pymetrix.stats.kupiec and dynamic_quantile, new after 0.1.0a30"),
}


def floor_spec(plugin: str) -> SpecifierSet:
    deps = tomllib.loads((ROOT / "packages" / plugin / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    for dep in deps:
        m = re.fullmatch(r"pymetrix\s*([<>=!~].*)", dep.split(";")[0].strip())
        if m:
            return SpecifierSet(m.group(1))
    raise SystemExit(f"{plugin}: no pymetrix requirement in its pyproject.toml")


def plugins_for_tests(plugin: str) -> list[str]:
    """The other first-party plugins that ``plugin``'s tests need: those its ``test`` extra names."""
    extras = tomllib.loads((ROOT / "packages" / plugin / "pyproject.toml").read_text(encoding="utf-8"))["project"].get(
        "optional-dependencies", {})
    names = [re.match(r"\s*([A-Za-z0-9_.-]+)", req).group(1).lower().replace("_", "-") for req in extras.get("test", [])]
    return [n for n in names if n.startswith("pymetrix-") and n != plugin and (ROOT / "packages" / n).is_dir()]


def released() -> list[Version]:
    with urllib.request.urlopen("https://pypi.org/pypi/pymetrix/json", timeout=60) as r:
        data = json.load(r)
    return sorted(Version(v) for v, files in data["releases"].items() if files and not all(f.get("yanked") for f in files))


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False, **kw)


def check(plugin: str, versions: list[Version], work: Path) -> str:
    spec = floor_spec(plugin)
    target_spec = spec
    if plugin in PENDING:
        needs, why = PENDING[plugin]
        if Version(needs) in spec and not any(v in spec for v in versions if v < Version(needs)):
            raise SystemExit(f"{plugin}: its floor ({spec}) has caught up with PENDING ({needs}); remove the entry")
        target_spec = SpecifierSet(f">={needs}")
        print(f"{plugin}: floor {spec} is known to be too low ({why}); testing against >={needs}")
    allowed = [v for v in versions if v in target_spec]
    if not allowed:
        print(f"::notice::{plugin}: no pymetrix on PyPI satisfies {target_spec} yet; skipped")
        return "skipped"
    oldest = allowed[0]
    print(f"\n=== {plugin} with pymetrix {oldest} (floor {spec}) ===", flush=True)
    here = work / plugin
    env_dir, dist, tree = here / "venv", here / "dist", here / "tree"
    run([sys.executable, "-m", "venv", str(env_dir)]).check_returncode()
    py = str(env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    run([py, "-m", "pip", "install", "-q", "--upgrade", "pip", "build"]).check_returncode()
    run([py, "-m", "build", "-q", "--wheel", "-o", str(dist), str(ROOT / "packages" / plugin)]).check_returncode()
    wheel = next(dist.glob("*.whl"))
    # the first-party plugins its tests use (its [test] extra: pymetrix-ha's check against pymetrix-macro's DSGE
    # solution), from this checkout as the plugin itself is
    helpers = [str(ROOT / "packages" / name) for name in plugins_for_tests(plugin)]
    install = run([py, "-m", "pip", "install", "-q", f"pymetrix[excel,qt]=={oldest}", str(wheel), *helpers,
                   "pytest", "pytest-timeout", "pytest-qt"])
    if install.returncode:
        print(f"::error::{plugin}: could not be installed with pymetrix {oldest}")
        return "failed"
    # the checkout's layout without its src and pyproject.toml: the plugin's folder and the core tests' helpers, with
    # their conftest (outside the plugin's folder, so pytest does not load it; pymetrix-macro's conftest takes its
    # fixtures from it)
    shutil.copytree(ROOT / "packages" / plugin, tree / "packages" / plugin,
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", "dist"))
    shutil.copytree(ROOT / "tests", tree / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(tree / "tests"), PYMETRIX_SLOW="")
    folder = tree / "packages" / plugin
    tests = run([py, "-m", "pytest", "-q", "-m", "not slow", "-p", "no:cacheprovider", "--timeout=600",
                 "--rootdir", str(folder), "tests"], cwd=folder, env=env)
    where = run([py, "-c", "import pymetrix; print(pymetrix.__version__, pymetrix.__file__)"], cwd=work,
                capture_output=True, text=True).stdout.strip()
    print(f"{plugin}: tested with pymetrix {where}")
    if not where.startswith(str(oldest)) or str(ROOT) in where:
        raise SystemExit(f"{plugin}: the tests did not use pymetrix {oldest} from PyPI ({where})")
    if tests.returncode:
        print(f"::error::{plugin} fails with pymetrix {oldest}, the oldest its floor ({spec}) allows")
        return "failed"
    return f"passed with {oldest}"


def main(argv: list[str]) -> int:
    plugins = argv or sorted(p.name for p in (ROOT / "packages").iterdir() if (p / "pyproject.toml").exists())
    versions = released()
    results = {}
    with tempfile.TemporaryDirectory(prefix="plugin-floors-") as tmp:
        for plugin in plugins:
            results[plugin] = check(plugin, versions, Path(tmp))
    print("\nplugin floors:")
    for plugin, outcome in results.items():
        print(f"  {plugin}: {outcome}")
    return 1 if "failed" in results.values() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
