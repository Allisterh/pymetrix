"""Report each first-party plugin whose code changed since its last release without a new version.

A plugin's version is its identity: ``pymetrix.capabilities()`` and a saved project report it, and a client compares
it with the set it was tested with. A plugin released as 0.1.0a4 whose source then changes, still saying 0.1.0a4,
looks the same as the release on PyPI though it is not. This script compares each plugin in packages/ with its last
release tag (``<plugin>-v<version>``, as docs/releasing.md makes them): the commits since that tag that touch the
plugin's source or its pyproject.toml (its requirements), and whether its version is still the tag's.

    python scripts/check_plugin_versions.py            # a report; exit status 0
    python scripts/check_plugin_versions.py --strict   # exit status 1 if any plugin needs a new version
    python scripts/check_plugin_versions.py --json     # the report as JSON

Each plugin is one of: ``needs a new version`` (its source changed since its last tag, version unchanged),
``requirements changed`` (only its pyproject.toml changed, as when a release raises every plugin's floor: the release on
PyPI asks for an older pymetrix than this checkout's copy, under the same version), ``new version`` (its version is past
its last tag's: the owner has bumped it for the next release), ``unchanged`` (as released) or ``never released`` (no
tag). The tags must be in the clone (``git fetch --tags``; a shallow clone has none): with no
release tag at all, the script says so and exits with status 2.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]
WATCHED = ("src", "pyproject.toml")  # what a release ships: the code and the requirements (not the tests)


def _git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def plugin_version(folder: Path) -> str:
    """The version the plugin says it is: its ``_version.py`` (hatch reads it from there), else pyproject's."""
    for path in sorted(folder.glob("src/*/_version.py")):
        m = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", path.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    m = re.search(r"""(?m)^version\s*=\s*["']([^"']+)["']""", (folder / "pyproject.toml").read_text(encoding="utf-8"))
    return m.group(1) if m else ""


def release_tags(plugin: str, root: Path = ROOT) -> list[tuple[Version, str]]:
    """The plugin's release tags, oldest first: (version, tag)."""
    found = []
    for tag in _git("tag", "--list", f"{plugin}-v*", root=root).split():
        try:
            found.append((Version(tag.removeprefix(f"{plugin}-v")), tag))
        except InvalidVersion:
            continue
    return sorted(found)


def check_plugin(plugin: str, root: Path = ROOT) -> dict:
    """One plugin: its version, its last release tag, the commits since that touch what it ships, and its status."""
    folder = root / "packages" / plugin
    version = plugin_version(folder)
    tags = release_tags(plugin, root)
    out = {"plugin": plugin, "version": version, "last_tag": None, "tag_version": None, "commits": [], "files": []}
    if not tags:
        return {**out, "status": "never released"}
    tag_version, tag = tags[-1]
    paths = [f"packages/{plugin}/{p}" for p in WATCHED]
    commits = _git("log", "--format=%h %s", f"{tag}..HEAD", "--", *paths, root=root).splitlines()
    files = _git("diff", "--name-only", tag, "HEAD", "--", *paths, root=root).splitlines()
    out.update({"last_tag": tag, "tag_version": str(tag_version), "commits": commits, "files": files})
    if Version(version) > tag_version:
        return {**out, "status": "new version"}
    if any("/src/" in f for f in files):
        return {**out, "status": "needs a new version"}
    return {**out, "status": "requirements changed" if files else "unchanged"}


def report(root: Path = ROOT) -> list[dict]:
    plugins = sorted(p.name for p in (root / "packages").iterdir() if (p / "pyproject.toml").is_file())
    return [check_plugin(p, root) for p in plugins]


def have_tags(root: Path = ROOT) -> bool:
    """Whether the clone has any plugin's release tags (a shallow clone in CI has none)."""
    return bool(_git("tag", "--list", "pymetrix-*-v*", root=root).split())


def main(argv: list[str]) -> int:
    if not have_tags():
        print("no plugin release tags in this clone (git fetch --tags; a shallow clone has none): nothing to compare")
        return 2
    rows = report()
    if "--json" in argv:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            where = f" (last release {r['last_tag']})" if r["last_tag"] else ""
            print(f"{r['plugin']} {r['version']}: {r['status']}{where}")
            if r["status"] in ("needs a new version", "requirements changed"):
                for c in r["commits"]:
                    print(f"    {c}")
                print(f"    files: {', '.join(r['files'])}")
    stale = [r["plugin"] for r in rows if r["status"] == "needs a new version"]
    floors = [r["plugin"] for r in rows if r["status"] == "requirements changed"]
    if stale:
        print(f"\nneed a new version before the next release (source changed): {', '.join(stale)}")
    if floors:
        print(f"requirements changed since their release (a new version if they are to be released with them): {', '.join(floors)}")
    return 1 if stale and "--strict" in argv else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
