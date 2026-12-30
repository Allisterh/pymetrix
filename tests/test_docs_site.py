"""The documentation site's sources (scripts/build_docs_site.py): every relative link in the assembled folder resolves,
the internal pages stay out, and every page is in the navigation. The generated images (docs/images.toml,
scripts/make_docs_images.py): each is placed where the file says, exists and has alternative text; the home page's
cards link to pages that exist; the How do I pages' In the app and In code sections are tabs; without the images the
site still assembles. Needs MkDocs (docs/requirements.txt), which the docs workflow installs; skipped without it. The
images themselves are rendered (one page's, as a check) only where PySide6 is installed."""

import importlib.util
import json
import os
import posixpath
import re
from pathlib import Path

import pytest

pytest.importorskip("mkdocs")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
FENCE = re.compile(r"^\s*(```|~~~)")
IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?")
# a 1x1 white PNG: what the tests place, as the images are rendered only when the site is built
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c63f8ffff3f0005fe02fea7d6a4000000"
                    "0049454e44ae426082")


def _load():
    spec = importlib.util.spec_from_file_location("build_docs_site", ROOT / "scripts" / "build_docs_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_images(module, folder):
    """Every image docs/images.toml names, as a stand-in file."""
    spec = module.load_image_spec()
    names = [f"app/{i['file']}.png" for i in spec["app"]]
    names += [f"gallery/{i['name']}{suffix}" for i in spec["gallery"] for suffix in (".png", ".svg")]
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(PNG if name.endswith(".png") else b"<svg xmlns='http://www.w3.org/2000/svg'/>")
    for item in spec.get("card", []):  # a result card, showing an image as the real ones do
        (folder / "cards").mkdir(parents=True, exist_ok=True)
        image = f' <img src="pmx-image:{item["window"]}" alt="a window">' if "window" in item else ""
        (folder / "cards" / f"{item['name']}.html").write_text(
            f'<figure class="pmx-diagram" role="group" aria-label="a stand-in for {item["name"]}">{item["name"]}{image}'
            '<a href="pmx-page:how-do-i/estimate-and-test-an-equation.md">the page</a></figure>\n', encoding="utf-8")
    return spec


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    module = _load()
    out = tmp_path_factory.mktemp("docs-site")
    _fake_images(module, out / "images")
    assembler = module.assemble(out / "docs-src", out / "docs-nav.json", verbose=False, images=out / "images")
    return module, assembler, out / "docs-src", out / "docs-nav.json"


def _prose(text: str) -> str:
    """The text outside fenced code blocks, with code spans blanked."""
    kept, fence = [], None
    for line in text.split("\n"):
        m = FENCE.match(line)
        if fence:
            fence = None if m and m.group(1) == fence else fence
        elif m:
            fence = m.group(1)
        else:
            kept.append(line)
    return re.sub(r"(`+)(?:(?!\1).)+?\1", "", "\n".join(kept))


def test_every_relative_link_resolves(site):
    _, assembler, staging, _ = site
    assert assembler.unresolved == []
    broken, checked = [], 0
    for page in sorted(staging.rglob("*.md")):
        rel = page.relative_to(staging).as_posix()
        for target in LINK.findall(_prose(page.read_text(encoding="utf-8"))):
            assert not target.startswith("pymetrix:"), f"{rel}: help link left as it is: {target}"
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith(("#", "//")):
                continue
            path = target.split("#")[0]
            checked += 1
            if not (staging / posixpath.normpath(posixpath.join(posixpath.dirname(rel), path))).is_file():
                broken.append(f"{rel}: {target}")
    assert not broken, "links that do not resolve in the site:\n" + "\n".join(broken)
    assert checked > 500  # the guide alone links to dozens of pages: the rewriting ran


def test_links_to_unpublished_files_go_to_github(site):
    _, _, staging, _ = site
    text = (staging / "how-do-i" / "index.md").read_text(encoding="utf-8")
    assert "](https://github.com/GeoffHeenan/pymetrix/tree/main/examples/course)" in text  # a folder
    assert "](estimate-a-var.md)" in text  # a task page, moved next to the index
    guide = (staging / "guide.md").read_text(encoding="utf-8")
    assert "](how-do-i/estimate-the-effect-of-a-policy-change.md)" in guide  # a link whose text runs over two lines


def test_internal_pages_are_left_out(site):
    module, _, staging, _ = site
    pages = {p.relative_to(staging).as_posix() for p in staging.rglob("*.md")}
    for name in ("releasing.md", "pitch.md"):
        assert name not in pages
    assert not any(p.startswith("notes/") for p in pages)
    assert {p for p in pages if p.startswith("design/")} == set(module.INCLUDED_DESIGN)
    assert "index.md" in pages and "how-do-i/index.md" in pages and "project/changelog.md" in pages


LANDING = ROOT / "site" / "pymetrix.org"
LANDING_PAGES = sorted(LANDING.rglob("*.html"))


def test_the_landing_site_links_to_pages_the_documentation_has(site):
    """The pages at pymetrix.org (site/pymetrix.org) link into docs.pymetrix.org: each link names a page the
    documentation site builds, so renaming a page breaks this test rather than the live site."""
    _, _, staging, _ = site
    links = {path for page in [*LANDING_PAGES, LANDING / "_redirects"]
             for path in re.findall(r'https://docs\.pymetrix\.org/([^"#\s]*)', page.read_text(encoding="utf-8"))}
    assert len(links) > 15
    for path in sorted(links):
        page = path.rstrip("/")
        found = [staging / "index.md"] if not page else [staging / f"{page}.md", staging / page / "index.md"]
        assert any(f.is_file() for f in found), f"https://docs.pymetrix.org/{path}"
    text = (LANDING / "index.html").read_text(encoding="utf-8")
    assert "Applied macroeconometrics, from data to forecast report." in text  # the docs home page's tagline


def test_the_landing_site_links_to_its_own_pages(site):
    """Every address on pymetrix.org that its own pages, its sitemap or the documentation names exists, with the
    section it points at; and every page has the same header and footer, which lead to all the tools."""
    def check(where, path, anchor):
        target = LANDING / path
        target = target / "index.html" if path.endswith("/") or not path else target
        assert target.is_file(), f"{where}: pymetrix.org/{path}"
        if anchor:
            assert f'id="{anchor}"' in target.read_text(encoding="utf-8"), f"{where}: pymetrix.org/{path}#{anchor}"

    frames = set()
    for page in LANDING_PAGES:
        text = page.read_text(encoding="utf-8")
        for path, anchor in re.findall(r'(?:href|src|content)="(?:https://pymetrix\.org)?/([^"#]*)#?([^"]*)"', text):
            check(page.name, path, anchor)
        for anchor in re.findall(r'href="#([\w-]+)"', text):
            assert f'id="{anchor}"' in text, f"{page}: #{anchor}"
        header = text[text.index("<header>"):text.index("</header>")].replace(' aria-current="page"', "")
        frames.add(header + text[text.index("<footer>"):text.index("</footer>")])
    assert len(frames) == 1, "the pages' headers or footers differ"
    tools = {f"/{p.parent.relative_to(LANDING).as_posix()}/".replace("/./", "/")
             for p in LANDING_PAGES if p.name == "index.html"}
    assert tools == set(re.findall(r'href="(/[^"]*)"', frames.pop()))
    listed = re.findall(r"<loc>https://pymetrix\.org(/[^<]*)</loc>", (LANDING / "sitemap.xml").read_text(encoding="utf-8"))
    assert set(listed) == tools
    _, _, staging, _ = site
    for page in [*staging.rglob("*.md"), ROOT / "mkdocs.yml"]:
        for path, anchor in re.findall(r"https://pymetrix\.org/([\w/-]*)#?([\w-]*)", page.read_text(encoding="utf-8")):
            check(page.name, path, anchor)


def test_every_page_is_in_the_navigation(site):
    module, _, staging, nav_file = site

    config = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_Loader)

    class Config:
        nav = config["nav"]

    module.NAV_FILE, saved = nav_file, module.NAV_FILE
    try:
        nav = module.on_config(Config).nav
    finally:
        module.NAV_FILE = saved

    def leaves(item):
        if isinstance(item, str):
            yield item
        elif isinstance(item, list):
            for x in item:
                yield from leaves(x)
        elif isinstance(item, dict):
            for x in item.values():
                yield from leaves(x)

    listed = [leaf for leaf in leaves(nav) if not leaf.startswith("https://pymetrix.org/")]  # the way to the main site
    assert len(listed) == len(set(listed)), "a page is in the navigation twice"
    pages = {p.relative_to(staging).as_posix() for p in staging.rglob("*.md")}
    # mkdocs.yml's not_in_nav: the pages linked from others rather than listed (API by object's class pages), each a
    # pattern "/folder/*.md" here
    patterns = [line.strip() for line in (config.get("not_in_nav") or "").split("\n") if line.strip()]
    assert all(re.fullmatch(r"/[\w/-]+/\*\.md", p) for p in patterns), patterns
    unlisted = {p for p in pages if any(posixpath.dirname(p) == pat[1:-len("/*.md")] for pat in patterns)}
    assert set(listed) <= pages and set(listed) | unlisted == pages
    assert len(pages - set(listed)) > 500  # a page per public class
    help_topics = [p for p in listed if p.startswith("help/") and p != "help/index.md"]
    assert len(help_topics) > 80
    groups = [next(iter(g)) for g in json.loads(nav_file.read_text(encoding="utf-8"))["help"]]
    assert "Other topics" not in groups, \
        "a help topic is in no group: add it to HELP_GROUPS in scripts/build_docs_site.py"


# plugins whose import adds help topics (pymetrix.extension.add_help_topic): test_capabilities imports them, and the
# site must not change when it ran first in the same process
_PLUGIN_APPS = ("pymetrix_eviews.app", "pymetrix_finance.app", "pymetrix_ha.app", "pymetrix_fiscal.app", "pymetrix_r.app",
                "pymetrix_text.app")
_HELP_IDS = ("import json, sys; sys.path.insert(0, {scripts!r}); import build_docs_site as m; from pathlib import Path; "
             "a = m.Assembler(Path({staging!r}), Path({nav!r}), Path({images!r})); a.help_topics(); print(json.dumps(sorted(a.topic_ids)))")


def test_the_help_topics_published_do_not_depend_on_the_plugins_imported(tmp_path):
    """The site's help topics are pymetrix's own, in either order: assembled in a fresh process that imports no plugin,
    and here after importing the plugins (and adding a topic as a plugin does), the same topics, all in a group."""
    import importlib
    import subprocess
    import sys

    fresh = subprocess.run(
        [sys.executable, "-c", _HELP_IDS.format(scripts=str(ROOT / "scripts"), staging=str(tmp_path / "fresh"),
                                                nav=str(tmp_path / "fresh-nav.json"), images=str(tmp_path / "none"))],
        capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert fresh.returncode == 0, fresh.stderr
    alone = set(json.loads(fresh.stdout.strip().splitlines()[-1]))

    from pymetrix import help as pmx_help
    from pymetrix.extension import add_help_topic

    imported = []
    for name in _PLUGIN_APPS:
        try:
            importlib.import_module(name)
            imported.append(name)
        except ImportError:
            pass
    plugin_ids = {i for i in pmx_help._TOPICS if not pmx_help._is_core_topic(i)}
    added = "a-plugins-topic-for-the-docs-site-test"
    add_help_topic(added, "A plugin's topic", "Added by a test, as a plugin adds its topics.")
    try:
        assert not pmx_help._is_core_topic(added) and pmx_help._is_core_topic("least-squares")
        module = _load()
        assembler = module.Assembler(tmp_path / "after", tmp_path / "after-nav.json", tmp_path / "none")
        groups = assembler.help_topics()
    finally:
        pmx_help._TOPICS.pop(added, None)
        pmx_help._TOPIC_MODULES.pop(added, None)
    assert assembler.topic_ids == alone
    assert added not in assembler.topic_ids and not (assembler.topic_ids & plugin_ids)
    assert "Other topics" not in [title for title, _ in groups]
    if imported:  # where the plugins are importable (all of them in the main CI; the EViews plugin in the docs workflow)
        assert plugin_ids, f"{imported} added no help topic"


class _Loader(yaml.SafeLoader):
    """mkdocs.yml's ``!!python/...`` tags read as nothing: only the navigation is needed."""


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


# -- the generated images, the home page and the tabs ------------------------------------------------------------------


def test_every_image_exists_and_has_alt_text(site):
    _, assembler, staging, _ = site
    assert assembler.missing == []
    seen = 0
    for page in sorted(staging.rglob("*.md")):
        rel = page.relative_to(staging).as_posix()
        for alt, src in IMAGE.findall(_prose(page.read_text(encoding="utf-8"))):
            if re.match(r"^[a-z][a-z0-9+.-]*:", src, re.IGNORECASE):
                continue
            seen += 1
            assert alt.strip(), f"{rel}: an image without alternative text: {src}"
            assert (staging / posixpath.normpath(posixpath.join(posixpath.dirname(rel), src))).is_file(), f"{rel}: {src}"
    assert seen >= len(assembler.placed)


def test_the_images_are_where_docs_images_toml_puts_them(site):
    module, assembler, staging, _ = site
    spec = module.load_image_spec()
    for item in spec["app"]:
        text = (staging / "how-do-i" / f"{item['page']}.md").read_text(encoding="utf-8")
        src = f"../images/app/{item['file']}.png"
        assert f"![{module._alt(item['alt'])}]({src})" in text, item["file"]
        where = text.index(src)
        if item.get("place", "top") == "app":  # under In the app, in its tab
            assert text.index('=== "In the app"') < where < text.index('=== "In code"'), item["file"]
        else:  # above the first section
            assert where < text.index("\n## "), item["file"]
    gallery = (staging / "gallery.md").read_text(encoding="utf-8")
    home = (staging / "index.md").read_text(encoding="utf-8")
    for item in spec["gallery"]:
        assert f"](images/gallery/{item['name']}.png)" in gallery and f"(images/gallery/{item['name']}.svg)" in gallery
        assert (f"](images/gallery/{item['name']}.png)" in home) == bool(item.get("home")), item["name"]
    assert sum(1 for i in spec["gallery"] if i.get("home")) >= 3
    assert f"](images/{spec['home']['hero']['file']})" in home
    assert "<!-- gallery-strip -->" not in home and "<!-- hero-picture -->" not in home  # the marks are filled in


def test_the_mapping_names_real_pages_steps_and_links(site):
    """Each [[app]] image is for a How do I page, and a dialog's command is one of the page's steps."""
    module, _, staging, _ = site
    spec = module.load_image_spec()
    pages = {p.path.stem for p in module._howto_pages()}
    steps = _how_do_i_steps()
    for item in spec["app"]:
        assert item["page"] in pages, item
        assert item["alt"].strip() and len(item["alt"]) > 20, item
        if "dialog" in item and item["page"] in steps:
            used = [name for name, _, _ in steps[item["page"]]] + (["ExportReport"] if item["page"] == "make-a-report" else [])
            assert used.count(item["dialog"]) >= int(item.get("occurrence", 1)), item
    names = [i["file"] for i in spec["app"]] + [i["name"] for i in spec["gallery"]]
    assert len(names) == len(set(names))
    for item in spec["gallery"]:
        assert (staging / item["link"]).is_file(), item
        assert ("page" in item) != ("demo" in item) and ("object" in item or "figure" in item), item
        if "page" in item:
            assert item["page"] in pages, item


def _how_do_i_steps():
    spec = importlib.util.spec_from_file_location("_how_do_i_steps_for_docs", ROOT / "tests" / "test_how_do_i.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError:  # its own needs (matplotlib) missing: the steps go unchecked
        return {}
    return module.STEPS


def test_the_home_page_cards_link_to_pages_that_exist(site):
    _, _, staging, _ = site
    text = (staging / "index.md").read_text(encoding="utf-8")
    assert "Applied macroeconometrics, from data to forecast report." in text
    assert "pip install --pre pymetrix" in text
    grids = re.findall(r'<div class="grid cards[^"]*" markdown>(.*?)</div>', text, re.S)
    assert len(grids) >= 3  # the tracks, what's inside, the strip
    links = [t for grid in grids for t in LINK.findall(grid)]
    assert len(links) > 20
    for target in links:
        if target.startswith("https://"):
            assert target.startswith(("https://github.com/GeoffHeenan/pymetrix/", "https://pymetrix.org/")), target
            continue
        assert (staging / target.split("#")[0]).is_file(), target
    for label in ("Get started", "How do I", "GitHub"):
        assert re.search(rf"\[[^\]]*{label}[^\]]*\]\([^)]+\)\{{ \.md-button", text), label
    assert "overview.md" in text  # the README, published as the overview


def test_the_how_do_i_pages_have_tabs_for_the_app_and_code(site):
    module, _, staging, _ = site
    for page in module._howto_pages():
        text = (staging / "how-do-i" / page.path.name).read_text(encoding="utf-8")
        assert '\n=== "In the app"\n' in text and '\n=== "In code"\n' in text, page.path.name
        assert "\n## In the app\n" not in text and "\n## In code\n" not in text
        tab = text.split('=== "In code"', 1)[1].split("\n## ", 1)[0]
        assert all(not line or line.startswith("    ") for line in tab.strip("\n").split("\n")), page.path.name


def test_the_site_assembles_without_the_images(tmp_path):
    module = _load()
    assembler = module.assemble(tmp_path / "docs-src", tmp_path / "docs-nav.json", verbose=False, images=tmp_path / "none")
    assert assembler.placed == [] and assembler.missing
    staging = tmp_path / "docs-src"
    assert not (staging / "images").exists()
    assert "No images in this build" in (staging / "gallery.md").read_text(encoding="utf-8")
    home = (staging / "index.md").read_text(encoding="utf-8")
    assert "](gallery.md)" in home and "images/" not in home
    how = (staging / "how-it-works.md").read_text(encoding="utf-8")
    assert how.count(module.NOT_DRAWN) == 2 and "images/" not in how  # the cards say they are drawn with the images
    assert "pmx-svg--wide" in how  # the hand-drawn diagrams need no images
    assert assembler.unresolved == []


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="the app's images need PySide6")
def test_make_docs_images_renders_a_pages_images(tmp_path):
    """One page's images, rendered from the app off-screen and drawn by pymetrix: a dialog, a window, a chart."""
    pytest.importorskip("qtconsole")
    import subprocess
    import sys

    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("QT_SCALE_FACTOR", None)
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_docs_images.py"), str(tmp_path), "--only", "estimate-a-var"],
                          env=env, capture_output=True, text=True, timeout=600)  # a process of its own: its Qt scale
    assert done.returncode == 0, done.stderr[-2000:]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["skipped"] == {}
    module = _load()
    for name in ("app/var-dialog.png", "app/var-irf.png", "gallery/impulse-responses.png", "gallery/impulse-responses.svg"):
        assert name in manifest["made"] and (tmp_path / name).stat().st_size > 1000, name
    width, height = module.png_size(tmp_path / "app" / "var-irf.png")
    assert width >= 2 * 1000  # drawn at twice the pixels


# -- the mission and design pages, and their diagrams ------------------------------------------------------------------

SVG = re.compile(r"<svg\b[^>]*>", re.S)
FIGURE = re.compile(r"<figure\b[^>]*>", re.S)


def test_the_why_and_how_pages_are_there_and_linked(site):
    _, _, staging, _ = site
    why = (staging / "why.md").read_text(encoding="utf-8")
    how = (staging / "how-it-works.md").read_text(encoding="utf-8")
    home = (staging / "index.md").read_text(encoding="utf-8")
    assert why.split("\n# ", 1)[1].startswith("Why PyMetrix\n") and "\n# How PyMetrix works\n" in how
    for heading in ("A public good for economic policy", "Built for teaching", "A home for communities of practice",
                    "Replicable and auditable, by people and by AI"):
        assert f"\n## {heading}\n" in why, heading
    for heading in ("Separate pieces", "A result remembers how it was made", "One result, every surface",
                    "Every click is code"):
        assert f"\n## {heading}" in how, heading
    assert "](how-it-works.md)" in why and "](why.md)" in how
    assert "](why.md)" in home and "](how-it-works.md)" in home  # the mission strip, and the trust strip
    assert 'class="pmx-mission"' in home
    for text in (why, how):  # every mark filled in, every placeholder made a link
        assert "<!-- diagram:" not in text and "<!-- generated:" not in text and "pmx-image:" not in text
        assert "pmx-page:" not in text
    assert why.count("pmx-svg--wide") == 1 and how.count("pmx-svg--wide") == 2  # the audit trail on both, the pipeline
    assert "a stand-in for result-anatomy" in how and "a stand-in for one-result" in how
    # the generated cards' links, as URLs from the page (how-it-works.md is served at how-it-works/)
    assert 'src="../images/app/equation-diagnostics.png"' in how
    assert 'href="../how-do-i/estimate-and-test-an-equation/"' in how


def test_every_diagram_has_a_text_alternative(site):
    """Each diagram is a figure with an aria-label, or an SVG with role="img" and a title it is labelled by; an image
    in one has alternative text."""
    _, _, staging, _ = site
    seen = 0
    for name in ("why.md", "how-it-works.md", "index.md"):
        text = (staging / name).read_text(encoding="utf-8")
        for tag in FIGURE.findall(text):
            if "pmx-diagram" not in tag:
                continue
            seen += 1
            assert "pmx-diagram--svg" in tag or re.search(r'aria-label="[^"]{40,}"', tag) or "stand-in" in tag, (name, tag)
        for tag in SVG.findall(text):
            seen += 1
            assert 'role="img"' in tag, (name, tag)
            label = re.search(r'aria-labelledby="([^"]+)"', tag)
            assert label, (name, tag)
            title = re.search(rf'<title id="{label.group(1)}">([^<]+)</title>', text)
            assert title and len(title.group(1)) > 100, (name, label.group(1))
        for tag in re.findall(r"<img\b[^>]*>", text):
            assert re.search(r'alt="[^"]+"', tag), (name, tag)
    assert seen >= 10  # the hub, the comparison, the audit trail (two SVGs) twice, the pipeline (two), the cards


def test_the_diagrams_ids_are_unique_on_each_page(site):
    _, _, staging, _ = site
    for name in ("why.md", "how-it-works.md"):
        ids = re.findall(r'\bid="([^"]+)"', (staging / name).read_text(encoding="utf-8"))
        assert ids and len(ids) == len(set(ids)), name


def test_the_audit_trails_numbers_are_the_examples():
    """The hand-drawn audit trail quotes the example's result: its coefficient, sample, observations and data
    fingerprint are checked against the real fit, so the picture cannot drift from the numbers."""
    pymetrix = pytest.importorskip("pymetrix")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = pymetrix.Dataset.example("sample_macro")
        fit = pymetrix.Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]").fit(data, method=pymetrix.OLS())
    text = (ROOT / "docs" / "assets" / "diagrams" / "audit-trail.html").read_text(encoding="utf-8")
    coef = dict(zip(fit.params.names, fit.params.values))["dlog(y)"]
    p = fit.provenance
    for fact in (f"{coef:.4f}", f"{p.sample[0]} to {p.sample[1]}", f"{p.nobs} observations", p.data_fingerprint):
        assert fact in text, fact


def test_make_docs_images_draws_the_result_cards(tmp_path):
    """The cards are drawn from the real result: its coefficients, provenance, views and the step that made it."""
    pytest.importorskip("matplotlib")
    import sys

    spec = importlib.util.spec_from_file_location("make_docs_images", ROOT / "scripts" / "make_docs_images.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    items = {i["kind"]: i for i in module.load_spec()["card"]}
    pages = module.Pages()
    saved = list(sys.path)  # the cards' script adds tests/ to the path: put back exactly what was there (pytest's own
    try:                    # entry for tests/ included, which later tests in this process import _helpers through)
        anatomy = module.card(items["anatomy"], pages, tmp_path)[0].read_text(encoding="utf-8")
        surfaces = module.card(items["surfaces"], pages, tmp_path)[0].read_text(encoding="utf-8")
    finally:
        sys.path[:] = saved
    session = pages.run(items["anatomy"]["page"])[0]
    fit = session.objects["fit"]
    from pymetrix.views import titles

    for text in (anatomy, surfaces):
        assert text.startswith("<figure") and 'aria-label="' in text and "\n\n" not in text  # one raw HTML block
    assert "1.0446" in anatomy and fit.provenance.data_fingerprint in anatomy
    assert all(f"<li>{t}</li>" in anatomy for t in titles(fit))
    assert session.producer("fit").code.replace("'", "&#x27;") in anatomy
    assert 'src="pmx-image:app/equation-diagnostics.png"' in surfaces and "fit-report.html" in surfaces
    assert "Appendix: where the numbers come from" in surfaces and "In [3]:" in surfaces
    assert (tmp_path / "fit-report.html").stat().st_size > 1000


def test_the_course_material_is_published_under_teaching(site):
    """Each course notebook is a page of its text and code with a note on getting and running it; a course's README is
    its index and a lecture's notes a page of their own; the navigation lists them under Teaching, notes before the
    notebook; the instructor solutions stay off the site."""
    module, _, staging, nav_file = site
    lab = (staging / "teaching" / "forecasting" / "F2_comparing_forecasts.md").read_text(encoding="utf-8")
    assert lab.startswith("# Lab F2. Comparing forecasts\n")
    assert '!!! note "A notebook: run it to see the results"' in lab
    assert "https://github.com/GeoffHeenan/pymetrix/raw/main/examples/forecasting/F2_comparing_forecasts.ipynb" in lab
    assert "```python\n" in lab and "](../../install.md)" in lab
    index = (staging / "teaching" / "forecasting" / "index.md").read_text(encoding="utf-8")
    assert "](F1_loss_and_efficiency.md)" in index  # the README's links to the notebooks now go to their pages
    assert (staging / "teaching" / "course" / "01_consumption-notes.md").is_file()
    assert not (staging / "teaching" / "forecasting" / "00_start_here.md").exists()
    assert not any("solution" in p.name for p in (staging / "teaching").rglob("*.md"))
    courses = json.loads(nav_file.read_text(encoding="utf-8"))["teaching"]
    course = [next(iter(i.values())) for i in courses["Example course"]]
    assert course.index("teaching/course/01_consumption-notes.md") + 1 == course.index("teaching/course/01_consumption.md")
    assert next(iter(courses["Forecasting course"][0].values())) == "teaching/forecasting/index.md"


def test_the_replication_gallery_has_a_page_per_entry_with_its_results(site):
    """Each replication notebook is a page under Reference, Replication gallery, after the overview and in the order of
    its table, and shows what the notebook printed (the published value beside pymetrix's), unlike the courses'."""
    module, _, staging, nav_file = site
    page = (staging / "replications" / "greene_count.md").read_text(encoding="utf-8")
    assert page.startswith("# Count models: doctor visits in the German health care data\n")
    assert '!!! note "A notebook, with the results of its last run"' in page
    assert '<div class="pmx-output" markdown="0">' in page and "published" in page  # a comparison table
    assert "```text\n" in page  # printed text, such as a summary
    assert "](../replications.md)" in page
    overview = (staging / "replications.md").read_text(encoding="utf-8")
    assert "](replications/greene_count.md)" in overview  # the table's links go to the entries' pages
    entries = [next(iter(e.values())) for e in json.loads(nav_file.read_text(encoding="utf-8"))["replications"]]
    notebooks = sorted(p.stem for p in (ROOT / "examples" / "replications").glob("*.ipynb"))
    assert sorted(e.removeprefix("replications/").removesuffix(".md") for e in entries) == notebooks
    linked = [line.split("(replications/")[1].split(".md")[0] for line in overview.splitlines()
              if line.startswith("| [") and "(replications/" in line]
    assert [e.removeprefix("replications/").removesuffix(".md") for e in entries] == linked
