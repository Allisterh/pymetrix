"""The documentation site draws its class diagrams with its own copy of Mermaid, so its pages load nothing from a CDN."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _assets() -> dict[str, str]:
    tree = ast.parse((ROOT / "scripts" / "build_docs_site.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ASSETS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("scripts/build_docs_site.py has no ASSETS")


def test_mermaid_is_served_from_the_site():
    """mkdocs.yml loads the copy the build puts on the site (with ``mermaid`` defined, Material does not fetch it from
    unpkg.com); the file is in the repository and named in THIRD-PARTY-NOTICES.md."""
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    block = re.search(r"^extra_javascript:\n((?:  - .*\n)+)", config, re.M)
    assert block, "mkdocs.yml has no extra_javascript"
    scripts = re.findall(r"  - (\S+)", block.group(1))
    assert "assets/javascripts/mermaid.min.js" in scripts
    assert not any("://" in s for s in scripts), "a script loaded from another site"
    sources = [repo for repo, site in _assets().items() if site == "assets/javascripts/mermaid.min.js"]
    assert len(sources) == 1 and (ROOT / sources[0]).stat().st_size > 1_000_000
    version = re.search(r"mermaid-(\d+\.\d+\.\d+)\.min\.js$", sources[0]).group(1)
    assert f"**Mermaid** {version}" in (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
