"""Assemble the documentation site's sources into one folder, for MkDocs (https://docs.pymetrix.org).

    python scripts/build_docs_site.py            # assemble build/docs-src/ (then: mkdocs build --strict)
    python scripts/build_docs_site.py --build    # assemble, then mkdocs build --strict (into build/site/)
    python scripts/build_docs_site.py --serve    # assemble, then mkdocs serve (a preview at http://127.0.0.1:8000)
    python scripts/build_docs_site.py --images --build   # make the images first (scripts/make_docs_images.py)

The documentation is spread over the repository: docs/, the task pages in src/pymetrix/howto/, the root's README,
CHANGELOG, GOVERNANCE, CONTRIBUTING, SECURITY and TRADEMARKS, and the in-app help topics (``add_topic`` in src/pymetrix/help.py
and the modules it loads). This script copies the published ones into build/docs-src/ (gitignored, rebuilt each
time), where mkdocs.yml's ``docs_dir`` points:

- every relative link is rewritten: to a page the site publishes, as a link to that page; to anything else in the
  repository (code, notebooks, examples, tests, internal notes), as an absolute link to it on GitHub's ``main``;
- ``pymetrix:topic/...`` help links become links to the exported help topic (or the How do I page, or the
  Defaults page); other ``pymetrix:`` links (to a dialog's help) become their text;
- the task pages' front matter is dropped, its ``summary`` kept as the page's description, and a page that is a
  walkthrough (``pymetrix.howto.has_walkthrough``) gets a tip under "In the app": follow it step by step in the app,
  View → Guide → How do I → its title (``WALKTHROUGH_TIP``);
- the help topics are written as pages under help/, grouped in the navigation by ``HELP_GROUPS`` below; only
  pymetrix's own: a plugin's topics are left out, whichever plugins this process has imported;
- the generated images (``docs/images.toml``; scripts/make_docs_images.py makes them into build/docs-images/) are
  placed: on the How do I pages, a result's window above the first section and a dialog under "In the app"; the
  charts on gallery.md (written here) and in the home page's strip. An image that was not made is left out, so the
  site builds without them;
- each How do I page's "In the app" and "In code" sections become two content tabs (``in_tabs``);
- the diagrams are put in place of their marks (``DIAGRAM_MARK``: docs/assets/diagrams/, hand-written SVG and HTML;
  ``GENERATED_MARK``: the result cards make_docs_images.py draws), with their links made URLs from the page.

The order of the How do I pages and the help topics' groups are not written in mkdocs.yml: this script writes them to
build/docs-nav.json, and ``on_config`` below (mkdocs.yml loads this file as a hook) puts them into the navigation.

Pages left out on purpose (``EXCLUDED``): the release procedure, internal notes, the pitch, the promotional lines and
the internal design notes. Links to them go to GitHub. tests/test_docs_site.py checks that every link in the assembled folder resolves.
"""

from __future__ import annotations

import html
import json
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "build" / "docs-src"
NAV_FILE = ROOT / "build" / "docs-nav.json"
GITHUB = "https://github.com/GeoffHeenan/pymetrix"

# repository files published as pages, outside docs/: repository path -> site path
ROOT_PAGES = {
    "README.md": "overview.md",  # the project's front page; the site's home is docs/index.md
    "CHANGELOG.md": "project/changelog.md",
    "GOVERNANCE.md": "project/governance.md",
    "CONTRIBUTING.md": "project/contributing.md",
    "SECURITY.md": "project/security.md",
    "TRADEMARKS.md": "project/trademarks.md",
}

# docs/ pages left out of the site (their links go to GitHub): fnmatch-style patterns on the path under docs/
EXCLUDED = ("releasing.md", "pitch.md", "principles-promo.md", "notes/*", "design/*")
# ... except these design notes, which read as public design documents
INCLUDED_DESIGN = ("design/plugins.md", "design/provenance.md")

# files the site uses that are not pages: repository path -> site path
ASSETS = {
    "src/pymetrix_app/icons/pymetrix.png": "assets/logo.png",
    "docs/assets/extra.css": "assets/extra.css",
    # Mermaid, for the class diagrams, served from the site rather than a CDN (THIRD-PARTY-NOTICES.md: MIT)
    "docs/assets/javascripts/mermaid-11.17.2.min.js": "assets/javascripts/mermaid.min.js",
    "docs/assets/mathjax.js": "assets/mathjax.js",
    # the "Download for Windows" buttons: the newest release's setup, looked up when clicked
    "docs/assets/windows-setup.js": "assets/windows-setup.js",
    # MathJax, for the formulas, served from the site rather than a CDN (THIRD-PARTY-NOTICES.md: Apache-2.0)
    "docs/assets/javascripts/mathjax-3.2.2-tex-svg.js": "assets/javascripts/mathjax.js",
}

# help topics published elsewhere on the site: topic id -> site path
TOPIC_PAGES = {"defaults": "defaults.md", "how-do-i": "how-do-i/index.md"}
# the course material, published as pages under Teaching: repository folder -> (site folder, navigation title). Each
# notebook becomes a page of its text and code (they are saved without outputs: run them to see the results), with a
# link to download it; a folder's README is its index page; a lecture's notes (a .md beside its notebook) a page of
# their own. examples/solutions, the instructor's answers, stays on GitHub only.
COURSES = {
    "examples/course": ("teaching/course", "Example course"),
    "examples/forecasting": ("teaching/forecasting", "Forecasting course"),
}
COURSE_SKIP = ("00_start_here.ipynb",)
# the replication gallery's notebooks, published as pages under Reference, Replication gallery, after its overview
# (docs/replications.md, whose table orders them). Unlike the courses' they are saved with their results, which are
# the point (the published value beside pymetrix's), so their pages show them.
REPLICATIONS = ("examples/replications", "replications")  # the forecasting pack's README as a notebook: the README is its page already
HOWTO_PREFIX = "howto-"

# the help topics' groups in the navigation, in order; a topic in none of them goes under "Other topics"
HELP_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Getting oriented", ("start-here", "coming-from-eviews", "coming-from-iris", "coming-from-r-stata", "terms", "algebraic-notation", "chart-look", "chart-data",
                          "exercises")),
    ("Data and workflow", ("data-connectors", "get-data", "large-data", "derived-series", "samples", "selections-and-loops",
                           "generate-for-each", "frequency-conversion", "temporal-disaggregation", "index-numbers", "matrices",
                           "distributions-and-moments", "rounding-in-surveys", "seasonal-adjustment", "trend-cycle-filters",
                           "programs-and-projects", "reports", "report-a-problem", "check-for-updates", "custom-estimators", "translation-framework")),
    ("Regression and estimation", ("least-squares", "regression-arrays", "instrumental-variables", "systems",
                                   "maximum-likelihood", "quantile-regression", "robust-regression", "nonparametric",
                                   "bayesian-equations", "simulation-estimation", "ardl", "count-series",
                                   "diagnostic-tests", "general-to-specific", "specification-sensitivity", "margins",
                                   "bootstrap-bands", "shapley-r2", "selection-stability")),
    ("Panels and microeconometrics", ("panel-data", "panel-data-tools", "dynamic-panels", "interactive-fixed-effects",
                                      "conditional-logit", "nested-and-mixed-logit", "survival-analysis",
                                      "treatment-effects", "staggered-did", "synthetic-did", "double-ml",
                                      "causal-forest", "shift-share", "spatial", "shap-values", "conformal-prediction", "inequality-and-mobility",
                                      "machine-learning-classifiers", "learner-tuning",
                                      "factor-analysis", "k-means-clusters")),
    ("Time series and VARs", ("unit-roots", "cointegration", "var", "structural-var", "proxy-svar", "bayesian-var",
                              "large-and-switching-vars", "tvp-var", "panel-var", "local-projections", "garch",
                              "markov-switching", "markov-chains", "smooth-transition", "generalised-impulse-responses",
                              "interventions", "spectral-analysis", "state-space", "at-risk", "reverse-stress", "tail-model-evaluation", "financial-conditions",
                              "business-cycle-dating", "real-time-gaps")),
    ("Forecasting and nowcasting", ("forecast-workflow", "density-evaluation", "fan-charts", "nowcasting", "nowcasting-models", "nowcast-evaluation",
                                    "real-time-data", "vintage-archives", "component-bridges", "midas", "surveillance-heatmaps",
                                    "early-warning-signals")),
    ("Models and their solution", ("model-solution", "qpm", "multivariate-filter", "forward-looking-models", "dynare-files", "perturbation",
                                   "global-sensitivity", "likelihood-gradient", "particle-smoother", "policy-rules")),
]

# the generated images (scripts/make_docs_images.py, which docs/images.toml drives): made into IMAGES, copied into the
# site's images/ and placed on the How do I pages, the gallery page and the home page's strip
IMAGES = ROOT / "build" / "docs-images"
IMAGE_SPEC = ROOT / "docs" / "images.toml"
HOWTO_DIR = "src/pymetrix/howto/"
GALLERY_PAGE = "gallery.md"
GALLERY_MARK = "<!-- gallery-strip -->"  # in docs/index.md: the home page's strip of charts goes here
HERO_MARK = "<!-- hero-picture -->"  # and the picture beside its title (docs/images.toml: [home])

# under "In the app" on a task page that is a walkthrough (the Guide panel of pymetrix-guide); the link is relative to
# the page's source, src/pymetrix/howto/
WALKTHROUGH_TIP = """!!! tip "Follow this step by step in the app"
    **View → Guide → How do I → {title}**. The Guide panel takes you through these steps one at a time: **Open…**
    opens each step's dialog filled in, **Show me** runs it, and each step is ticked when its result is there. In
    the app's help, the page's **Walk me through this** opens it. The Guide is in the
    [pymetrix-guide plugin](../../../packages/pymetrix-guide/README.md), which is experimental
    (`pip install --pre "pymetrix[guide]"`; the walkthroughs come with its release after 0.1.0a1).
"""

# the API reference (scripts/make_api_reference.py): its rows' names link to their entries on the API pages
API_INDEX = "reference/reference.md"
API_NAV = "API by area"  # the navigation's section for the API pages, under Reference
CLASS_NAV = "API by object"  # its section for the class pages' index and families (scripts/make_class_pages.py)
GALLERY_NAV = "Replication gallery"  # the replication gallery: its overview, then a page per entry (REPLICATIONS)
_ROW_NAME = re.compile(r"^(\|(?:[^|`]*\|)?\s*)`([\w.]+)`(\s*\|)")

IMAGE_SUFFIXES = {".png", ".svg", ".jpg", ".jpeg", ".gif", ".webp"}

# the diagrams: a page's line "<!-- diagram: <name> -->" becomes docs/assets/diagrams/<name>.html (hand-written inline SVG
# and HTML, coloured by the site's CSS variables so it follows the light and dark schemes), and "<!-- generated:
# cards/<name>.html -->" the fragment make_docs_images.py drew from a real result (docs/images.toml: [[card]]). In
# both, "pmx-image:<name>" is a generated image and "pmx-page:<page>.md" a page of the site, as URLs from the page.
DIAGRAMS = ROOT / "docs" / "assets" / "diagrams"
DIAGRAM_MARK = re.compile(r"^<!-- diagram: ([\w-]+) -->[ \t]*$", re.M)
GENERATED_MARK = re.compile(r"^<!-- generated: ([\w/.-]+\.html) -->[ \t]*$", re.M)
_PLACEHOLDER = re.compile(r"pmx-(image|page):([^\"'\s>]+)")
NOT_DRAWN = ('<p class="pmx-not-drawn"><em>This picture is drawn from a real result when the site is built with its '
             "images (<code>python scripts/build_docs_site.py --images --build</code>).</em></p>")

_FENCE = re.compile(r"^\s*(```|~~~)")
_CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+?\1")
_INLINE = re.compile(r"(!?)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*(<[^>]*>|[^)\s]+)(\s+\"[^\"]*\")?\s*\)")
_REFDEF = re.compile(r"^([ ]{0,3}\[[^\]\n]+\]:[ \t]*)(\S+)(.*)$", re.MULTILINE)
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def _excluded(docs_path: str) -> bool:
    from fnmatch import fnmatch

    return docs_path not in INCLUDED_DESIGN and any(fnmatch(docs_path, p) for p in EXCLUDED)


def _howto_pages() -> list:
    sys.path.insert(0, str(ROOT / "src"))
    from pymetrix.howto import pages

    return pages()


def page_map() -> dict[str, str]:
    """Every published Markdown file: repository path -> site path."""
    out = dict(ROOT_PAGES)
    for path in sorted((ROOT / "docs").rglob("*.md")):
        rel = path.relative_to(ROOT / "docs").as_posix()
        if rel.startswith("assets/") or _excluded(rel):
            continue
        out[f"docs/{rel}"] = "how-do-i/index.md" if rel == "how-do-i/README.md" else rel
    for page in _howto_pages():
        out[page.path.relative_to(ROOT).as_posix()] = f"how-do-i/{page.path.name}"
    for repo_dir, (site_dir, _) in COURSES.items():
        for path in sorted((ROOT / repo_dir).iterdir()):
            if path.name in COURSE_SKIP or path.suffix not in (".ipynb", ".md"):
                continue
            rel = path.relative_to(ROOT).as_posix()
            if path.name == "README.md":
                out[rel] = f"{site_dir}/index.md"
            elif path.suffix == ".md":
                out[rel] = f"{site_dir}/{path.stem}-notes.md"
            else:
                out[rel] = f"{site_dir}/{path.stem}.md"
    repo_dir, site_dir = REPLICATIONS
    for path in sorted((ROOT / repo_dir).glob("*.ipynb")):
        out[path.relative_to(ROOT).as_posix()] = f"{site_dir}/{path.stem}.md"
    return out


def replication_nav(pages: dict[str, str]) -> list[dict[str, str]]:
    """The gallery's entries for the navigation, in the order of the overview's table (a notebook it does not link
    comes last, by name)."""
    repo_dir, _ = REPLICATIONS
    table = (ROOT / "docs" / "replications.md").read_text(encoding="utf-8")
    order = {name: i for i, name in enumerate(re.findall(r"examples/replications/([\w-]+)\.ipynb\)", table))}
    entries = sorted((repo for repo in pages if repo.startswith(repo_dir + "/") and repo.endswith(".ipynb")),
                     key=lambda repo: (order.get(Path(repo).stem, len(order)), repo))
    return [{_notebook_title(ROOT / repo): pages[repo]} for repo in entries]


def _output(output: dict) -> str:
    """A code cell's output on its page: a table (pandas' HTML) as it is, in a box that scrolls sideways when it is
    wide; printed text and anything else as plain text. Empty for what a page cannot show (an image, an error)."""
    data = output.get("data", {})
    if output.get("output_type") == "stream":
        text = "".join(output.get("text", ""))
    elif "text/html" in data:
        table = "\n".join(line for line in "".join(data["text/html"]).splitlines() if line.strip())
        return f'<div class="pmx-output" markdown="0">\n{table}\n</div>'
    else:
        text = "".join(data.get("text/plain", ""))
    text = text.strip("\n")
    if not text:
        return ""
    fence = "````" if "```" in text else "```"
    return f"{fence}text\n{text}\n{fence}"


def _notebook_title(path: Path) -> str:
    """A notebook's title: its first Markdown heading."""
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "markdown":
            for line in "".join(cell["source"]).splitlines():
                if line.startswith("# "):
                    return line[2:].strip()
    return path.stem


def course_nav(pages: dict[str, str]) -> dict[str, list]:
    """The Teaching section's generated parts: each course's pages, its README first, then its notes and notebooks
    in the order of their file names (01, 02, ...; F1, F2, ...)."""
    from pymetrix.help import _front_matter

    out: dict[str, list] = {}
    for repo_dir, (_, title) in COURSES.items():
        items = []
        # a lecture's notes before its notebook (01_consumption.md, then 01_consumption.ipynb)
        for repo, site in sorted(pages.items(), key=lambda kv: (Path(kv[0]).stem, Path(kv[0]).suffix != ".md")):
            if not repo.startswith(repo_dir + "/"):
                continue
            path = ROOT / repo
            if path.name == "README.md":
                items.insert(0, {"Overview": site})
            elif path.suffix == ".md":
                meta, _ = _front_matter(path.read_text(encoding="utf-8"))
                items.append({f"{meta.get('title') or path.stem} (notes)": site})
            else:
                items.append({_notebook_title(path): site})
        out[title] = items
    return out


class Assembler:
    """Writes the site's sources into ``staging`` and the navigation's generated sections into ``nav_file``."""

    def __init__(self, staging: Path = STAGING, nav_file: Path = NAV_FILE, images: Path = IMAGES) -> None:
        self.staging, self.nav_file, self.images = staging, nav_file, images
        self.image_spec = load_image_spec()
        self.placed: list[str] = []  # the generated images the pages show, as site paths
        self.missing: list[str] = []  # those in docs/images.toml that were not made, so are left out
        self.pages = page_map()
        self.assets: dict[str, str] = dict(ASSETS)  # repository path -> site path, images found on the way too
        self.unresolved: list[tuple[str, str]] = []  # (site page, link) that no rule resolved
        self.topic_ids: set[str] = set()
        self.api_nav: list = []  # the API pages' navigation (scripts/make_api_pages.py)
        self.class_nav: list = []  # the class pages' navigation (scripts/make_class_pages.py)
        self.api_anchors: dict[str, str] = {}  # public name -> its API page and anchor, as a site path

    # links ---------------------------------------------------------------------------------------------------

    def topic_target(self, topic_id: str) -> str | None:
        """The site path of a help topic's page, or None when the site has no such topic."""
        if topic_id in TOPIC_PAGES:
            return TOPIC_PAGES[topic_id]
        if topic_id.startswith(HOWTO_PREFIX):
            return f"how-do-i/{topic_id[len(HOWTO_PREFIX):]}.md"
        if topic_id in self.topic_ids:
            return f"help/{topic_id}.md"
        return None

    def rewrite_target(self, target: str, source: str | None, site_path: str) -> str | None:
        """A link's new target, or None for "drop the link and keep its text". ``source`` is the repository path the
        link was written in (None for generated pages, whose only relative links are ``pymetrix:`` ones)."""
        if target.startswith("#") or target.startswith("mailto:"):
            return target
        if target.startswith("pymetrix:"):
            kind, _, key = target.removeprefix("pymetrix:").partition("/")
            found = self.topic_target(key) if kind == "topic" else None
            return posixpath.relpath(found, posixpath.dirname(site_path) or ".") if found else None
        if _SCHEME.match(target) or target.startswith("//"):
            return target
        if source is None:
            self.unresolved.append((site_path, target))
            return target
        path, _, anchor = target.partition("#")
        anchor = f"#{anchor}" if anchor else ""
        if not path:
            return target
        repo = posixpath.normpath(posixpath.join(posixpath.dirname(source), path.replace("%20", " ")))
        here = posixpath.dirname(site_path) or "."
        if repo in self.pages:
            return posixpath.relpath(self.pages[repo], here) + anchor
        full = ROOT / repo
        if repo.startswith("..") or not full.exists():
            self.unresolved.append((site_path, target))
            return target
        if full.is_file() and full.suffix.lower() in IMAGE_SUFFIXES:
            dest = self.assets.setdefault(repo, repo[len("docs/"):] if repo.startswith("docs/") else f"_repo/{repo}")
            return posixpath.relpath(dest, here)
        kind = "tree" if full.is_dir() else "blob"
        return f"{GITHUB}/{kind}/main/{repo}{anchor}"

    def rewrite_links(self, text: str, source: str | None, site_path: str) -> str:
        """Rewrite the links outside fenced code blocks; a link's text may run over lines, so the text between two
        fences is rewritten as one piece."""
        out, prose, fence = [], [], None

        def flush() -> None:
            if prose:
                out.append(self._rewrite_prose("\n".join(prose), source, site_path))
                prose.clear()

        for line in text.split("\n"):
            m = _FENCE.match(line)
            if fence:
                if m and m.group(1) == fence:
                    fence = None
                out.append(line)
            elif m:
                flush()
                fence = m.group(1)
                out.append(line)
            else:
                prose.append(line)
        flush()
        return "\n".join(out)

    def _rewrite_prose(self, chunk: str, source: str | None, site_path: str) -> str:
        def fix_ref(m: re.Match) -> str:
            new = self.rewrite_target(m.group(2).strip("<>"), source, site_path)
            return m.group(0) if new is None else m.group(1) + new + m.group(3)

        chunk = _REFDEF.sub(fix_ref, chunk)
        # code spans keep their text: link-like text in them is code, not a link
        spans: list[str] = []

        def hide(m: re.Match) -> str:
            spans.append(m.group(0))
            return f"\x00{len(spans) - 1}\x00"

        hidden = _CODE_SPAN.sub(hide, chunk)

        def fix(m: re.Match) -> str:
            bang, label, target, title = m.group(1), m.group(2), m.group(3).strip("<>"), m.group(4) or ""
            new = self.rewrite_target(target, source, site_path)
            if new is None:
                return label
            return f"{bang}[{label}]({new}{title})"

        hidden = _INLINE.sub(fix, hidden)
        return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], hidden)

    # pages ---------------------------------------------------------------------------------------------------

    def write(self, site_path: str, text: str) -> None:
        dest = self.staging / site_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")

    def markdown_page(self, repo_path: str, site_path: str) -> None:
        from pymetrix.help import _front_matter

        meta, text = _front_matter((ROOT / repo_path).read_text(encoding="utf-8"))
        text = self.walkthrough_tip(repo_path, text)
        text = self.rewrite_links(text, repo_path, site_path)
        if site_path == API_INDEX:  # after the rewriting: these links are the site's already
            text = link_api_names(text, self.api_anchors, site_path)
        if repo_path.startswith(HOWTO_DIR):
            text = in_tabs(self.place_images(text, Path(repo_path).stem, site_path))
        if GALLERY_MARK in text:
            text = text.replace(GALLERY_MARK, self.gallery_strip(site_path))
        text = DIAGRAM_MARK.sub(lambda m: self.fragment(diagram(m.group(1)), site_path) or "", text)
        text = GENERATED_MARK.sub(lambda m: self.generated(m.group(1), site_path), text)
        if HERO_MARK in text:
            hero = self.image_spec.get("home", {}).get("hero")
            picture = hero and self.picture(hero["file"], hero["alt"], site_path,
                                            posixpath.relpath(hero["link"], posixpath.dirname(site_path) or "."))
            text = text.replace(HERO_MARK, picture or "")
        head = []
        if meta.get("summary"):
            head.append(f"description: {json.dumps(str(meta['summary']), ensure_ascii=False)}")
        if meta.get("hide"):  # Material's: the navigation or table of contents hidden on this page
            hide = meta["hide"] if isinstance(meta["hide"], list) else [meta["hide"]]
            head.append("hide:\n" + "".join(f"  - {h}\n" for h in hide).rstrip("\n"))
        front = "---\n" + "\n".join(head) + "\n---\n\n" if head else ""
        self.write(site_path, front + text.lstrip("\n"))

    def notebook_page(self, repo_path: str, site_path: str) -> None:
        """A notebook as a page: its Markdown cells as they are and its code cells as Python blocks, after a note that
        says how to get and run it. The courses' notebooks are saved without outputs, so their pages show none; the
        replication gallery's are saved with them, and their pages show each code cell's output after it."""
        path = ROOT / repo_path
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        blob, raw = f"{GITHUB}/blob/main/{repo_path}", f"{GITHUB}/raw/main/{repo_path}"
        replication = repo_path.startswith(REPLICATIONS[0] + "/")
        parts = []
        for cell in cells:
            source = "".join(cell["source"]).strip("\n")
            if not source:
                continue
            if cell["cell_type"] == "markdown":
                parts.append(source)
            elif cell["cell_type"] == "code":
                parts.append(f"```python\n{source}\n```")
                if replication:
                    parts += [_output(o) for o in cell.get("outputs", [])]
        if parts and parts[0].startswith("# "):  # the title first, then the note
            title, _, rest = parts[0].partition("\n")
            parts[0] = rest.strip("\n")
        else:
            title = f"# {path.stem}"
        if replication:
            note = (f'!!! note "A notebook, with the results of its last run"\n\n'
                    f"    This page is the notebook [`{path.name}`]({blob}): its explanations, its code and what the code "
                    f"printed when it was last run (`examples/replications/make_notebooks.py` builds and runs each one). "
                    f"A test, `tests/test_replication_*.py`, checks the same numbers on every change, or weekly for an "
                    f"entry whose data cannot be kept in the repository. [Download it]({raw}) to run it yourself in an "
                    f"environment with pymetrix installed ([Install](../../docs/install.md)). "
                    f"[All the entries](../../docs/replications.md).")
        else:
            note = (f'!!! note "A notebook: run it to see the results"\n\n'
                    f"    This page is the notebook [`{path.name}`]({blob}) as text: its explanations and its code, without "
                    f"the results, which appear when it runs. [Download it]({raw}), then open it with `jupyter lab "
                    f"{path.name}` in an environment with pymetrix installed ([Install](../../docs/install.md)), or open the "
                    f"repository in GitHub Codespaces, where it runs with nothing to install.")
        text = "\n\n".join([title, note, *[p for p in parts if p]]) + "\n"
        self.write(site_path, self.rewrite_links(text, repo_path, site_path))

    # images ----------------------------------------------------------------------------------------------------

    def image(self, name: str, site_path: str) -> str | None:
        """The link to a generated image (``app/x.png``) from ``site_path``, or None when it was not made."""
        if not (self.images / name).is_file():
            if name not in self.missing:
                self.missing.append(name)
            return None
        target = f"images/{name}"
        if target not in self.placed:
            self.placed.append(target)
        return posixpath.relpath(target, posixpath.dirname(site_path) or ".")

    def picture(self, name: str, alt: str, site_path: str, link: str | None = None) -> str | None:
        """A generated image as Markdown, shown at half its pixels (they are drawn at 2x) and linking to ``link``
        (by default, the image itself, full size); None when it was not made."""
        src = self.image(name, site_path)
        if src is None:
            return None
        size = png_size(self.images / name)
        width = f' width="{size[0] // 2}"' if size else ""
        return f"[![{_alt(alt)}]({src}){{ loading=lazy{width} }}]({link or src})"

    def figure(self, name: str, alt: str, caption: str, site_path: str, kind: str = "window") -> str:
        """A figure: the image and its caption; empty when the image was not made. ``kind``, window or dialog, is
        its class (a dialog is shown narrower)."""
        picture = self.picture(name, alt, site_path)
        if picture is None:
            return ""
        lines = [f'<figure class="pmx-shot pmx-shot--{kind}" markdown="span">', picture]
        if caption:
            lines.append(f"<figcaption>{html.escape(caption)}</figcaption>")
        return "\n".join([*lines, "</figure>"]) + "\n"

    def fragment(self, text: str, site_path: str) -> str | None:
        """A diagram's HTML with its ``pmx-image:`` and ``pmx-page:`` links as URLs from the page (raw HTML's links are
        not rewritten by MkDocs, and a page is served as a folder: ``why.md`` at ``why/``); None when an image it
        shows was not made."""
        here = _page_url(site_path)
        missing = False

        def fix(m: re.Match) -> str:
            nonlocal missing
            kind, target = m.group(1), m.group(2)
            if kind == "page":
                if target not in self.pages.values() and not (self.staging / target).is_file():
                    self.unresolved.append((site_path, m.group(0)))
                return _url_from(_page_url(target), here)
            if self.image(target, site_path) is None:
                missing = True
                return ""
            return _url_from(f"images/{target}", here)

        text = _PLACEHOLDER.sub(fix, text).strip("\n")
        return None if missing else text + "\n"

    def generated(self, name: str, site_path: str) -> str:
        """A fragment make_docs_images.py drew (``cards/<name>.html``), or a line saying it is drawn with the images."""
        path = self.images / name
        if not path.is_file():
            if name not in self.missing:
                self.missing.append(name)
            return NOT_DRAWN
        return self.fragment(path.read_text(encoding="utf-8"), site_path) or NOT_DRAWN

    def place_images(self, text: str, stem: str, site_path: str) -> str:
        """A How do I page with its images (docs/images.toml): ``place = "top"`` above its first section,
        ``"app"`` at the start of its In the app section."""
        for item in self.image_spec.get("app", []):
            if item.get("page") != stem:
                continue
            block = self.figure(f"app/{item['file']}.png", item["alt"], item.get("caption", ""), site_path,
                                "window" if "object" in item else "dialog")
            if not block:
                continue
            if item.get("place", "top") == "app":
                text = re.sub(r"^## In the app[ \t]*\n", lambda m: m.group(0) + "\n" + block, text, count=1, flags=re.M)  # noqa: B023 (re.sub calls it at once)
            else:
                text = re.sub(r"^## ", lambda m: block + "\n" + m.group(0), text, count=1, flags=re.M)  # noqa: B023 (re.sub calls it at once)
        return text

    def gallery_cards(self, site_path: str, home: bool = False) -> list[str]:
        """A grid card for each chart (only those marked ``home`` for the home page): the chart, linking to its page,
        and its caption, with the SVG beside it on the gallery page."""
        here = posixpath.dirname(site_path) or "."
        cards = []
        for item in self.image_spec.get("gallery", []):
            if home and not item.get("home"):
                continue
            link = posixpath.relpath(item["link"], here)
            picture = self.picture(f"gallery/{item['name']}.png", item["alt"], site_path, link)
            if picture is None:
                continue
            line = f"    [{item['caption']}]({link})"
            svg = None if home else self.image(f"gallery/{item['name']}.svg", site_path)
            if svg:
                line += f" · [SVG]({svg})"
            cards.append(f"-   {picture}\n\n{line}")
        return cards

    def gallery_strip(self, site_path: str) -> str:
        """The home page's strip: the charts marked ``home``, and a link to the gallery."""
        cards = self.gallery_cards(site_path, home=True)
        link = f"[:octicons-arrow-right-24: The whole gallery]({posixpath.relpath(GALLERY_PAGE, posixpath.dirname(site_path) or '.')})"
        if not cards:
            return link + "\n"
        return '<div class="grid cards pmx-strip" markdown>\n\n' + "\n\n".join(cards) + "\n\n</div>\n\n" + link + "\n"

    def gallery_page(self) -> None:
        """gallery.md: every chart of docs/images.toml, then the app's windows, each linking to its page."""
        out = ["---", "hide:", "  - toc", "---", "", "# Gallery", "",
               "Every picture here is drawn by pymetrix itself, on the example data installed with it, when the site is "
               "built (`scripts/make_docs_images.py`): the charts are the figures of results, as `figure_of(result)` "
               "or a result's Graph view gives them, and the windows are the desktop app's, opened off-screen. Each "
               "links to the page with the steps and the code that make it.", "", "## Charts", ""]
        cards = self.gallery_cards(GALLERY_PAGE)
        if cards:
            out += ['<div class="grid cards pmx-gallery" markdown>', "", "\n\n".join(cards), "", "</div>", ""]
        else:
            out += ['!!! note "No images in this build"', "",
                    "    The images are made when the site is built: `python scripts/build_docs_site.py --images --build`.", ""]
        titles = {p.path.stem: p.title for p in _howto_pages()}
        shots = []
        for item in self.image_spec.get("app", []):
            if item.get("place", "top") != "top":
                continue
            page = f"how-do-i/{item['page']}.md"
            picture = self.picture(f"app/{item['file']}.png", item["alt"], GALLERY_PAGE, page)
            if picture is not None:
                shots.append(f"-   {picture}\n\n    [{titles.get(item['page'], item['page'])}]({page})")
        if shots:
            out += ["## In the app", "", '<div class="grid cards pmx-gallery" markdown>', "", "\n\n".join(shots), "",
                    "</div>", ""]
        self.write(GALLERY_PAGE, "\n".join(out))

    def copy_images(self) -> None:
        for target in self.placed:
            dest = self.staging / target
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.images / target.removeprefix("images/"), dest)

    def walkthrough_tip(self, repo_path: str, text: str) -> str:
        """A task page that is a walkthrough, with the tip under "In the app"; any other page as it is."""
        from pymetrix.howto import has_walkthrough

        page = next((p for p in _howto_pages() if f"src/pymetrix/howto/{p.path.name}" == repo_path), None)
        if page is None or not has_walkthrough(page):
            return text
        tip = WALKTHROUGH_TIP.format(title=page.title)
        return re.sub(r"^## In the app\n", lambda m: f"{m.group(0)}\n{tip}", text, count=1, flags=re.MULTILINE)

    def topic_page(self, t) -> None:
        from pymetrix.help import _TOPICS, reference_markdown

        site_path = f"help/{t.id}.md"
        out = [f"# {t.title}", "",
               f"*In the app: **Help → Help contents**, {t.title}.*", "", t.text]
        if t.see_also:
            out += ["", "## See also", ""]
            out += [f"- [{_TOPICS[s].title if s in _TOPICS else s}](pymetrix:topic/{s})" for s in t.see_also]
        if t.references:
            out += ["", "## References", ""] + [reference_markdown(r) for r in t.references]
        self.write(site_path, self.rewrite_links("\n".join(out) + "\n", None, site_path))

    def help_topics(self) -> list:
        """Export the help topics; return the navigation's groups: [(group title, [(topic title, site path)])]."""
        sys.path.insert(0, str(ROOT / "src"))
        from pymetrix.help import _is_core_topic, topics

        # pymetrix's own topics only: a plugin's (pymetrix.extension.add_help_topic) are in the app when the plugin is
        # installed, and are left out here whatever has been imported in this process, so the site is the same
        published = [t for t in topics()
                     if _is_core_topic(t.id) and t.id not in TOPIC_PAGES and not t.id.startswith(HOWTO_PREFIX)]
        self.topic_ids = {t.id for t in published}
        by_id = {t.id: t for t in published}
        for t in published:
            self.topic_page(t)
        groups, placed = [], set()
        for title, ids in HELP_GROUPS:
            members = sorted((by_id[i] for i in ids if i in by_id), key=lambda t: t.title.lower())
            placed |= {t.id for t in members}
            if members:
                groups.append((title, [(t.title, f"help/{t.id}.md") for t in members]))
        rest = sorted((t for t in published if t.id not in placed), key=lambda t: t.title.lower())
        if rest:
            groups.append(("Other topics", [(t.title, f"help/{t.id}.md") for t in rest]))
        lines = ["# Help topics", "",
                 "The background pages of the app's help (**Help → Help contents**): the statistics and econometrics "
                 "behind the dialogs, and how pymetrix does things. Each dialog's own help, with its settings, is in "
                 "the app.", ""]
        for title, members in groups:
            lines += [f"## {title}", ""] + [f"- [{name}]({posixpath.relpath(p, 'help')})" for name, p in members] + [""]
        self.write("help/index.md", "\n".join(lines))
        return groups

    def api_pages(self) -> None:
        """The API pages, by area (api/, scripts/make_api_pages.py) and by object (classes/,
        scripts/make_class_pages.py): mkdocstrings fills them in when MkDocs builds the site."""
        sys.path.insert(0, str(ROOT / "scripts"))
        import make_api_pages
        import make_class_pages

        stems = {p.path.stem for p in _howto_pages()}
        pages = make_api_pages.all_pages()
        model = make_class_pages.build_model(pages)
        self.api_nav, self.api_anchors = make_api_pages.write_pages(self.write, self.topic_ids, stems, pages,
                                                                    make_class_pages.area_links(model))
        self.class_nav, _ = make_class_pages.write_pages(self.write, model)

    def run(self) -> dict:
        if self.staging.exists():
            shutil.rmtree(self.staging)
        self.staging.mkdir(parents=True)
        groups = self.help_topics()  # first: topic links in the pages need to know which topics exist
        self.api_pages()  # then the API pages, whose anchors the API reference links to
        for repo_path, site_path in self.pages.items():
            if repo_path.endswith(".ipynb"):
                self.notebook_page(repo_path, site_path)
            else:
                self.markdown_page(repo_path, site_path)
        self.gallery_page()
        self.copy_images()
        for repo_path, site_path in self.assets.items():
            dest = self.staging / site_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / repo_path, dest)
        nav = {
            "how_do_i": [{p.title: f"how-do-i/{p.path.name}"} for p in _howto_pages()],
            "help": [{title: [{name: path} for name, path in members]} for title, members in groups],
            "api": self.api_nav,
            "teaching": course_nav(self.pages),
            "replications": replication_nav(self.pages),
            "classes": self.class_nav,
        }
        self.nav_file.write_text(json.dumps(nav, indent=1, ensure_ascii=False), encoding="utf-8")
        return nav


def load_image_spec(path: Path = IMAGE_SPEC) -> dict:
    import tomllib

    with open(path, "rb") as f:
        return tomllib.load(f)


def png_size(path: Path) -> tuple[int, int] | None:
    """A PNG's width and height in pixels, from its header."""
    head = path.read_bytes()[:24]
    if path.suffix.lower() != ".png" or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def diagram(name: str) -> str:
    """docs/assets/diagrams/<name>.html without its opening comment (which says what it is, for the repository)."""
    text = (DIAGRAMS / f"{name}.html").read_text(encoding="utf-8")
    return re.sub(r"\A\s*<!--.*?-->\s*", "", text, flags=re.S)


def _page_url(site_path: str) -> str:
    """The URL folder a page is served at (``a/b.md`` at ``a/b/``, ``a/index.md`` at ``a/``), or a file's own path."""
    if not site_path.endswith(".md"):
        return site_path
    stem = site_path[:-3]
    if stem == "index" or stem.endswith("/index"):
        return stem[:-len("index")]
    return stem + "/"


def _url_from(target: str, here: str) -> str:
    """``target`` (a site URL path) relative to the folder URL ``here``."""
    rel = posixpath.relpath(target or ".", here.rstrip("/") or ".")
    if target.endswith("/") and rel != ".":
        rel += "/"
    return "./" if rel == "." else rel


def _alt(text: str) -> str:
    """Alternative text that cannot end the Markdown image's brackets."""
    return text.replace("[", "(").replace("]", ")").replace("\n", " ")


def link_api_names(text: str, anchors: dict[str, str], site_path: str) -> str:
    """The API reference with each table row's name (its first cell, or a dialog row's second) linked to the name's
    entry on its API page."""
    here = posixpath.dirname(site_path) or "."

    def fix(m: re.Match) -> str:
        target = anchors.get(m.group(2))
        if target is None:
            return m.group(0)
        page, _, anchor = target.partition("#")
        return f"{m.group(1)}[`{m.group(2)}`]({posixpath.relpath(page, here)}#{anchor}){m.group(3)}"

    return "\n".join(_ROW_NAME.sub(fix, line, count=1) if line.startswith("| ") else line for line in text.split("\n"))


def in_tabs(text: str) -> str:
    """A How do I page's "In the app" and "In code" sections, one after the other, as two content tabs under one
    heading (Material's ``=== "..."`` blocks, pymdownx.tabbed): the reader picks one, and the choice holds on every
    page (content.tabs.link). A page without both, in that order, is left as it is."""
    found = re.search(r"^## In the app[ \t]*\n(.*?)^## In code[ \t]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not found:
        return text

    def indent(body: str) -> str:
        return "\n".join(("    " + line) if line.strip() else "" for line in body.strip("\n").split("\n"))

    tabs = (f"## In the app, or in code\n\n=== \"In the app\"\n\n{indent(found.group(1))}\n\n"
            f"=== \"In code\"\n\n{indent(found.group(2))}\n\n")
    return text[:found.start()] + tabs + text[found.end():]


def make_images(out: Path = IMAGES) -> int:
    """Run scripts/make_docs_images.py into ``out``."""
    return subprocess.call([sys.executable, str(ROOT / "scripts" / "make_docs_images.py"), str(out)], cwd=ROOT)


def assemble(staging: Path = STAGING, nav_file: Path = NAV_FILE, verbose: bool = True, images: Path = IMAGES) -> Assembler:
    a = Assembler(staging, nav_file, images)
    a.run()
    if verbose:
        pages = sum(1 for _ in staging.rglob("*.md"))
        print(f"-> {staging}: {pages} pages, {len(a.topic_ids)} help topics, {len(a.placed)} images")
        if a.missing:
            print(f"   {len(a.missing)} images in docs/images.toml were not made, so are left out"
                  + ("" if images.is_dir() else f" ({images} is missing: --images makes them)"))
        for page, link in a.unresolved:
            print(f"   unresolved link in {page}: {link}")
    return a


# the MkDocs hook (mkdocs.yml: hooks) ---------------------------------------------------------------------------

def on_config(config, **kwargs):
    """Fill the "How do I" and "Help topics" sections of the navigation, "API by area", "API by object" and the
    replication gallery's entries under Reference, and each course under Teaching, from build/docs-nav.json."""
    if not NAV_FILE.exists():
        raise SystemExit("build/docs-nav.json is missing: run python scripts/build_docs_site.py first")
    nav = json.loads(NAV_FILE.read_text(encoding="utf-8"))
    for item in config.nav or []:
        if isinstance(item, dict) and "How do I" in item:
            item["How do I"] = [{"Overview": "how-do-i/index.md"}, *nav["how_do_i"]]
        if isinstance(item, dict) and "Help topics" in item:
            item["Help topics"] = [{"Overview": "help/index.md"}, *nav["help"]]
        if isinstance(item, dict) and "Teaching" in item:
            courses = nav.get("teaching", {})
            item["Teaching"] = [{next(iter(x)): courses[next(iter(x))]}
                                if isinstance(x, dict) and next(iter(x)) in courses else x for x in item["Teaching"]]
        if isinstance(item, dict) and "Reference" in item:
            item["Reference"] = [{API_NAV: nav["api"]} if isinstance(x, dict) and API_NAV in x else
                                 {CLASS_NAV: nav["classes"]} if isinstance(x, dict) and CLASS_NAV in x else
                                 {GALLERY_NAV: [{"Overview": x[GALLERY_NAV]}, *nav.get("replications", [])]}
                                 if isinstance(x, dict) and GALLERY_NAV in x else x
                                 for x in item["Reference"]]
    return config


def main(argv: list[str]) -> int:
    if "--images" in argv and make_images() != 0:
        return 1
    assemble()
    if "--build" in argv:
        return subprocess.call([sys.executable, "-m", "mkdocs", "build", "--strict"], cwd=ROOT)
    if "--serve" in argv:
        return subprocess.call([sys.executable, "-m", "mkdocs", "serve"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
