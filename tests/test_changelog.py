"""The CHANGELOG's layout (docs/design/beta-plan.md, section 5 and item 11).

Each release has the same sections, those it needs, in this order: Added, Changed, Deprecated, Removed (breaking),
Results that change, Fixed; then Validation, Plugins and Development. The test reads the newest section (Unreleased,
which the release renames, or else the newest release), so the layout holds from the first release after 0.1.0a31
on; older releases keep the layout they shipped with. Each entry under Deprecated names the version that removes it
(tests/test_deprecations.py lists every deprecated name with that version)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ("Added", "Changed", "Deprecated", "Removed (breaking)", "Results that change", "Fixed", "Validation",
          "Plugins", "Development")
HEADING = re.compile(r"## (Unreleased|\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?: .+ \(\d{1,2} \w+ \d{4}\))")


def _newest() -> tuple[str, str]:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    parts = re.split(r"^(## .*)$", text, flags=re.MULTILINE)
    return parts[1], parts[2]


def _sections(body: str) -> list[tuple[str, str]]:
    parts = re.split(r"^### (.*)$", body, flags=re.MULTILINE)
    assert not parts[0].strip(), "the newest release starts with a section (### Added, ...), not text"
    return list(zip(parts[1::2], parts[2::2], strict=True))


def test_the_newest_release_has_the_fixed_layout():
    heading, body = _newest()
    assert HEADING.fullmatch(heading), f"{heading!r}: '## Unreleased' or '## <version>: <title> (<day> <Month> <year>)'"
    names = [name for name, _ in _sections(body)]
    unknown = [name for name in names if name not in LAYOUT]
    assert not unknown, f"{heading}: sections are {', '.join(LAYOUT)}; not {unknown}"
    assert names == sorted(names, key=LAYOUT.index) and len(set(names)) == len(names), (
        f"{heading}: the sections in the order {', '.join(LAYOUT)}, each once; not {names}")
    for name, text in _sections(body):
        assert re.search(r"^- ", text, flags=re.MULTILINE), f"{heading}, {name}: no entries (leave the section out)"


def test_each_deprecation_names_the_version_that_removes_it():
    heading, body = _newest()
    for name, text in _sections(body):
        if name != "Deprecated":
            continue
        for entry in re.split(r"^(?=- )", text, flags=re.MULTILINE):
            if entry.startswith("- "):
                assert re.search(r"\b(0\.\d+|\d+\.\d+\.\d+(?:a|b|rc)\d+)\b", entry), (
                    f"{heading}: say which version removes it: {entry[:120]!r}")
