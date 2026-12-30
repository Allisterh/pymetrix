"""The first-party plugins (``packages/*/src``) import from pymetrix only through its public surface for plugins:
``pymetrix.extension`` and the stable modules it lists (``pymetrix.extension.STABLE``), and no name starting with
``_`` from them (``__version__`` and other dunders are public). So pymetrix's internals can change, or move into a
plugin of their own (docs/design/plugin-split.md), without breaking the plugins, and a new first-party plugin cannot
start leaning on them unnoticed.

The plugin template's own ``tests/test_public_surface.py`` checks the same for one plugin; this covers every package
in ``packages/``, whether or not it is installed, since it reads the source.

What does not meet the rule today is in ``ALLOWED`` below, each with a reason. The list can only shrink: an entry
that no longer occurs fails until it is taken off. To take one off, add what the plugin needs to
``pymetrix.extension`` (raising the extension API's minor version, ``pymetrix.plugins.API``, with a line in its
history there) or import it from a stable module, and set the plugin's ``PluginInfo.api`` to the version it now needs.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from pymetrix.extension import STABLE

PACKAGES = Path(__file__).resolve().parents[1] / "packages"

# (package, the import as reported below) -> why it is allowed for now. Empty since extension API 1.13, which made
# public what pymetrix-ha, -eviews, -assistant, -timeseriesdesk, -r and -labbook took from inside pymetrix.
ALLOWED: dict[tuple[str, str], str] = {}


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def violations() -> dict[tuple[str, str], list[str]]:
    """{(package, import): [file:line, ...]} for every import of pymetrix outside the public surface."""
    found: dict[tuple[str, str], list[str]] = {}
    for f in sorted(PACKAGES.glob("*/src/**/*.py")):
        package = f.relative_to(PACKAGES).parts[0]
        where = f"{f.relative_to(PACKAGES).as_posix()}:"
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"), str(f))):
            bad: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == "pymetrix":
                if node.module not in STABLE:
                    bad.append(f"from {node.module}")
                else:
                    bad += [f"{node.module}.{a.name}" for a in node.names if _private(a.name)]
            elif isinstance(node, ast.Import):
                bad += [f"import {a.name}" for a in node.names if a.name.split(".")[0] == "pymetrix" and a.name not in STABLE]
            for b in bad:
                found.setdefault((package, b), []).append(f"{where}{node.lineno}")
    return found


def test_plugins_scanned():
    packages = {p.parents[2].name for p in PACKAGES.glob("*/src/*/__init__.py")}
    assert {"pymetrix-finance", "pymetrix-eviews", "pymetrix-ha", "pymetrix-assistant", "pymetrix-text"} <= packages


def test_first_party_plugins_import_only_the_public_surface():
    found = violations()
    new = {k: v for k, v in found.items() if k not in ALLOWED}
    assert not new, ("first-party plugins import pymetrix outside pymetrix.extension and extension.STABLE (add what "
                     "they need to pymetrix.extension, or import it from a stable module):\n"
                     + "\n".join(f"{pkg}: {imp} ({', '.join(lines)})" for (pkg, imp), lines in sorted(new.items())))


def test_the_allow_list_only_shrinks():
    found = violations()
    gone = sorted(k for k in ALLOWED if k not in found)
    assert not gone, f"no longer imported, take them off ALLOWED: {gone}"
    assert all(reason.strip() for reason in ALLOWED.values())


def test_the_rule_catches_what_it_should(tmp_path, monkeypatch):
    """A private module, a module outside the stable list and a private name from a stable one are each caught; a
    stable module's public names, pymetrix.__version__ and relative imports are not."""
    pkg = tmp_path / "pymetrix-probe" / "src" / "pymetrix_probe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "from pymetrix import Dataset, __version__\n"
        "from pymetrix.extension import api, capture\n"
        "from . import sibling\n"
        "def f():\n"
        "    from pymetrix._capture import capture\n"
        "    from pymetrix.models.solvers import ModelError\n"
        "    from pymetrix.data import _private\n"
        "    import pymetrix.threads\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "PACKAGES", tmp_path)
    assert sorted(imp for _, imp in violations()) == ["from pymetrix._capture", "from pymetrix.models.solvers",
                                                      "import pymetrix.threads", "pymetrix.data._private"]
