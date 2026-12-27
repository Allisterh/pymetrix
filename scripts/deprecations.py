"""What a release removes: the deprecated names due by a version, where each is kept, and their CHANGELOG entry.

    python scripts/deprecations.py 0.1.0b1            # the names due, grouped by what replaces them, and the places
    python scripts/deprecations.py 0.1.0b1 --changelog  # the "Removed (breaking)" entry, as Markdown

tests/fixtures/deprecations.json lists every deprecated name with the version that removes it
(tests/test_deprecations.py). Removing one takes away the ``renamed_arguments`` entry, the ``deprecated_alias`` or the
code that warns, and never its migration: ``renamed_call`` and a dialog's ``@migration`` stay, so projects and
recorded calls with the old name keep opening (docs/design/beta-plan.md, decision 11). Then the name comes off the
list, and the release's CHANGELOG names it under "Removed (breaking)" (docs/releasing.md, the first beta)."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
LISTED = ROOT / "tests" / "fixtures" / "deprecations.json"


def due(version: str) -> dict[str, dict[str, str]]:
    """The listed names that ``version`` removes."""
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    return {name: entry for name, entry in listed.items() if Version(entry["removal"]) <= Version(version)}


def _old(name: str) -> tuple[str, str]:
    """(the old name, how it is spelled: "argument" or "attribute") of a listed name."""
    if m := re.fullmatch(r".+\((\w+)=\)", name):
        return m.group(1), "argument"
    return name.rsplit(".", 1)[-1], "attribute"


def places(names: dict[str, dict[str, str]]) -> list[str]:
    """Where the due names are kept, as ``path:line: text``: each ``renamed_arguments`` and ``deprecated_alias`` that
    names one of their old names (``renamed_call`` lines are migrations, which stay)."""
    olds = {_old(name)[0] for name in names}
    out = []
    for path in sorted((ROOT / "src" / "pymetrix").rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "renamed_call(" in line or line.lstrip().startswith("#") or "def renamed_arguments" in line \
                    or "class deprecated_alias" in line:
                continue
            found = re.findall(r"renamed_arguments\(([^)]*)\)", line)
            hit = any(re.search(rf"\b{re.escape(old)}\s*=", args) for args in found for old in olds)
            alias = re.search(r"deprecated_alias\(\s*\"\w+\",\s*\"(\w+)\"", line)
            if hit or (alias and alias.group(1) in olds):
                out.append(f"{path.relative_to(ROOT).as_posix()}:{number}: {line.strip()}")
    return out


def changelog(names: dict[str, dict[str, str]], version: str) -> str:
    """The "Removed (breaking)" entry: the old names grouped by their replacement."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    single = []
    for name, entry in sorted(names.items()):
        old, kind = _old(name)
        if name.endswith("=)") or kind == "attribute" and entry["use"].startswith("."):
            where = name.removeprefix("pymetrix.").rsplit("(", 1)[0] if name.endswith("=)") else \
                name.removeprefix("pymetrix.").rsplit(".", 1)[0]
            spelled = f"{old}=" if name.endswith("=)") else f".{old}"
            groups[(spelled, entry["use"])].append(f"`{where}`")
        else:
            single.append(f"- **`{name.removeprefix('pymetrix.')}`** (deprecated since {entry['since']}): use "
                          f"{entry['use']}.")
    lines = [f"- **The names deprecated in {', '.join(sorted({e['since'] for e in names.values()}))}, removed in "
             f"{version}.** Code that uses them gets a `TypeError` or an `AttributeError`; projects and recorded "
             "calls with them still open and replay unchanged, since their migrations stay:"]
    for (old, new), where in sorted(groups.items()):
        lines.append(f"  - `{old}` as `{new}`: {', '.join(where)}.")
    return "\n".join(lines + single)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="the release that removes them, e.g. 0.1.0b1")
    parser.add_argument("--changelog", action="store_true", help="print the CHANGELOG entry")
    args = parser.parse_args()
    names = due(args.version)
    if args.changelog:
        print(changelog(names, args.version))
        return
    print(f"{len(names)} names due by {args.version}:")
    for name, entry in sorted(names.items()):
        print(f"  {name} -> {entry['use']}")
    print("\nwhere they are kept (renamed_call and @migration stay):")
    for place in places(names):
        print(f"  {place}")


if __name__ == "__main__":
    main()
