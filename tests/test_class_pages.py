"""The "API by object" pages of the documentation site (scripts/make_class_pages.py): the relations between classes
worked out from the annotations of a small package written here (string annotations, ``from __future__ import
annotations``, imports under ``TYPE_CHECKING``, ``X | None``, ``list[X]``, ``tuple[X, Y]``, a dataclass's fields,
inheritance through a private base); and on pymetrix itself, a page for every public class and only one, diagrams that
name only public classes, and links that go to pages and anchors the site has. Needs griffe (docs/requirements.txt);
skipped without it. Nothing here builds the site or touches the network."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import posixpath
import re
import sys
import textwrap
from pathlib import Path

import pytest

griffe = pytest.importorskip("griffe")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_class_pages as mcp  # noqa: E402

# a package whose annotations exercise what relations() reads
FIXTURE = {
    "shop/__init__.py": '''
        """A shop."""
        from __future__ import annotations

        from typing import TYPE_CHECKING, Optional

        from shop.goods import Basket, Item
        if TYPE_CHECKING:
            from shop.receipts import Receipt

        def buy(basket: "Basket", note: str = "") -> Optional["Receipt"]:
            """Buy what is in the basket."""

        def many(items: list[Item] | None = None) -> tuple[Basket, "dict[str, Receipt]"]:
            """Baskets and receipts."""

        def kind(cls: type[Item]) -> type[Basket]:
            """Only classes, not instances: neither accepted nor returned."""

        def unknown(x):
            """No annotations at all."""

        def _private(item: Item) -> Item:
            """Not public: not looked at."""
        ''',
    "shop/goods.py": '''
        from collections.abc import Mapping
        from dataclasses import dataclass


        class Item:
            """An item."""

            def price(self) -> float:
                """Its price."""


        class _Base:
            def label(self) -> str: ...


        class Basket(_Base):
            """A basket of items."""

            def __init__(self, first: Item) -> None:
                self.items = [first]

            def add(self, item: Item) -> Basket:
                """Add an item; the basket back."""

            @property
            def top(self) -> Item | None:
                """The first item."""

            def total(self):
                return 0.0


        class Hamper(Basket):
            """A basket in a box."""


        class Catalogue(Mapping[str, Item]):
            """Items by name: a mapping of items, not an item."""
        ''',
    "shop/receipts.py": '''
        from __future__ import annotations

        from dataclasses import dataclass

        from shop.goods import Basket


        @dataclass
        class Receipt:
            """What was bought."""

            basket: Basket
            amount: float = 0.0
        ''',
}
CLASSES = ["shop.goods.Item", "shop.goods.Basket", "shop.goods.Hamper", "shop.goods.Catalogue", "shop.receipts.Receipt"]
FUNCTIONS = ["shop.buy", "shop.many", "shop.kind", "shop.unknown"]


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    folder = tmp_path_factory.mktemp("src")
    for name, text in FIXTURE.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    collection = mcp.load(["shop"], [folder])
    return collection, mcp.relations(collection, CLASSES, FUNCTIONS)


def _paths(found) -> list[str]:
    return sorted(c.path for c in found)


def test_returned_by_reads_every_form_of_return_annotation(shop):
    _, rel = shop
    # Optional["Receipt"] (a string, imported under TYPE_CHECKING); "dict[str, Receipt]" inside a tuple
    assert _paths(rel.returned_by["shop.receipts.Receipt"]) == ["shop.buy", "shop.many"]
    # tuple[Basket, ...]; a method returning its own class; not type[Basket]
    assert _paths(rel.returned_by["shop.goods.Basket"]) == ["shop.goods.Basket.add", "shop.many"]
    # a property's annotation, Item | None
    assert _paths(rel.returned_by["shop.goods.Item"]) == ["shop.goods.Basket.top"]
    assert "shop.goods.Hamper" not in rel.returned_by and "shop.goods.Catalogue" not in rel.returned_by
    kinds = {c.path: c.kind for c in rel.returned_by["shop.goods.Item"] + rel.returned_by["shop.goods.Basket"]}
    assert kinds == {"shop.goods.Basket.top": "property", "shop.goods.Basket.add": "method", "shop.many": "function"}


def test_accepted_by_reads_parameters_and_constructors(shop):
    _, rel = shop
    # a string annotation, "Basket"; a dataclass's field (its generated constructor)
    assert _paths(rel.accepted_by["shop.goods.Basket"]) == ["shop.buy", "shop.receipts.Receipt.__init__"]
    # list[Item] | None; a method's parameter; a constructor's; not type[Item]; not the private function
    assert _paths(rel.accepted_by["shop.goods.Item"]) == ["shop.goods.Basket.__init__", "shop.goods.Basket.add",
                                                         "shop.many"]
    constructor = next(c for c in rel.accepted_by["shop.goods.Item"] if c.name == "__init__")
    assert constructor.kind == "constructor" and constructor.owner == "shop.goods.Basket"
    assert "shop.receipts.Receipt" not in rel.accepted_by


def test_inheritance_goes_through_private_bases_and_not_into_type_arguments(shop):
    _, rel = shop
    assert rel.parents["shop.goods.Hamper"] == ["shop.goods.Basket"]
    assert rel.children == {"shop.goods.Basket": ["shop.goods.Hamper"]}
    assert rel.parents["shop.goods.Basket"] == []  # _Base is private and has no public parent
    assert rel.parents["shop.goods.Catalogue"] == []  # a Mapping[str, Item], not an Item
    assert rel.bases["shop.goods.Basket"] == ["_Base"]


def test_the_callables_without_a_return_annotation_are_counted(shop):
    _, rel = shop
    assert _paths(rel.unannotated) == ["shop.goods.Basket.total", "shop.unknown"]
    # constructors are not counted; private members are not looked at
    assert "shop.goods.Basket.__init__" not in _paths(rel.callables)
    assert not any(c.name.startswith("_") for c in rel.callables)
    assert {c.path: c.documented for c in rel.callables}["shop.goods.Basket.total"] is False


def test_summary_is_the_first_sentence():
    assert mcp.summary("Posterior draws, e.g. from NUTS. Rows are draws.\n\nMore.") == "Posterior draws, e.g. from NUTS."
    assert mcp.summary("A one-liner without a full stop") == "A one-liner without a full stop"
    assert mcp.summary("Two\nlines. Then more.") == "Two lines."
    assert mcp.summary(None) == ""


# ------------------------------------------------------------------ on pymetrix


@pytest.fixture(scope="module")
def api_pages():
    import make_api_pages

    return make_api_pages.all_pages()


@pytest.fixture(scope="module")
def model(api_pages):
    return mcp.build_model(api_pages)


@pytest.fixture(scope="module")
def written(model):
    out: dict[str, str] = {}
    nav, _ = mcp.write_pages(out.__setitem__, model)
    return out, nav


def _public_classes() -> dict[str, str]:
    """pymetrix's public classes and the installed first-party plugins' (imported, independently of the script):
    where each is defined -> a name it is exported by."""
    import make_api_pages
    from pymetrix.extension import STABLE

    out: dict[str, str] = {}
    for module_name in ("pymetrix", *(m for m in STABLE if m != "pymetrix")):
        module = importlib.import_module(module_name)
        for n in getattr(module, "__all__", ()):
            obj = getattr(module, n)
            if inspect.isclass(obj):
                out.setdefault(make_api_pages.object_path(obj, module_name, n)[0], f"{module_name}.{n}")
    for p in make_api_pages.plugin_packages():
        if importlib.util.find_spec(p["module"]) is None:
            continue
        try:
            module = importlib.import_module(p["module"])
        except ImportError:
            continue
        for n in module.__all__:
            obj = getattr(module, n)
            if inspect.isclass(obj):
                out.setdefault(f"{obj.__module__}.{obj.__qualname__}", f"{p['module']}.{n}")
    return out


def test_every_public_class_has_exactly_one_page(model, written):
    pages, _ = written
    defined = {c.defined for c in model.classes}
    missing = sorted(f"{name} ({path})" for path, name in _public_classes().items() if path not in defined)
    assert not missing, "public classes with no page in API by object:\n" + "\n".join(missing)
    # one page each: each identifier documented on exactly one class page, and no two classes on one file
    documented: dict[str, list[str]] = {}
    for site_path, text in pages.items():
        if site_path.startswith("classes/") and not site_path.startswith(("classes/index", "classes/family-")):
            for ident in re.findall(r"^::: (\S+)$", text, re.M):
                documented.setdefault(ident, []).append(site_path)
    assert set(documented) == {c.path for c in model.classes}
    assert all(len(v) == 1 for v in documented.values()), {k: v for k, v in documented.items() if len(v) > 1}
    stems = [c.stem for c in model.classes]
    assert len({s.lower() for s in stems}) == len(stems)  # unique on a case-insensitive file system too


_COLLECTION = {}


def _collection(model):
    """The griffe collection the model was built from (loaded once for the tests)."""
    if "c" not in _COLLECTION:
        tops = sorted({c.path.split(".")[0] for c in model.classes})
        _COLLECTION["c"] = mcp.load(tops, [ROOT / "src", *(ROOT / "packages").glob("*/src")])
    return _COLLECTION["c"]


def test_the_families_and_known_relations(model):
    by_path = model.by_path
    family = {p: c.family for p, c in by_path.items()}
    assert family["pymetrix.var.FittedVAR"] == "results" and family["pymetrix.var.VAR"] == "settings"
    assert family["pymetrix.errors.DataError"] == "errors"
    assert family["pymetrix.commands.builtin.FitVAR"] == "dialogs"
    assert family["pymetrix.catalogues.Catalogue"] == "connectors"
    assert family["pymetrix.data.dataset.Dataset"] == "records"
    rel = model.relations
    assert "pymetrix.var.VAR.fit" in {c.path for c in rel.returned_by["pymetrix.var.FittedVAR"]}
    assert "pymetrix.var.FittedVAR.irf" in {c.path for c in rel.returned_by["pymetrix.var.IRF"]}
    assert "pymetrix.bvar.FittedBVAR" in rel.children["pymetrix.var.FittedVAR"]
    # every class is in a family the index lists, with a title
    assert {c.family for c in model.classes} <= set(model.families)


def test_the_diagrams_name_only_public_classes(model, written):
    pages, _ = written
    public = {c.name for c in model.classes}
    drawn = 0
    for site_path, text in pages.items():
        for block in re.findall(r"^```mermaid\n(.*?)^```$", text, re.M | re.S):
            drawn += 1
            lines = block.strip().split("\n")
            lines = lines[lines.index("classDiagram"):]  # after the front matter (Mermaid's config)
            labels = re.findall(r'^  class (c\d+)\["([^"]+)"\]$', block, re.M)
            ids = {i for i, _ in labels}
            assert labels and len(labels) <= mcp.MAX_NODES, site_path
            assert {name for _, name in labels} <= public, (site_path, {n for _, n in labels} - public)
            for line in lines[2:]:
                if not line.startswith("  class "):
                    ends = re.match(r"^  (c\d+) (<\|--|\.\.>) (c\d+)( : .+)?$", line)
                    assert ends and {ends.group(1), ends.group(3)} <= ids, (site_path, line)
    assert drawn >= 10


def _targets(text: str) -> list[str]:
    return re.findall(r"\]\(([^)\s]+)\)", text)


def test_the_links_go_to_pages_and_anchors_the_site_has(model, written, api_pages):
    """Every relative link on the class, family and index pages goes to a page written here or to an "API by area"
    page, and its anchor to an object documented there (a ``::: identifier``, or a documented member of one)."""
    import make_api_pages

    pages, _ = written
    area: dict[str, str] = {}
    make_api_pages.write_pages(area.__setitem__, pages=api_pages,
                               class_pages=mcp.area_links(model))
    site = {**area, **pages}
    collection = _collection(model)
    checked = 0
    for site_path, text in pages.items():
        for link in _targets(text):
            if re.match(r"^[a-z]+:", link):
                continue
            page, _, anchor = link.partition("#")
            dest = posixpath.normpath(posixpath.join(posixpath.dirname(site_path), page))
            assert dest in site, f"{site_path}: {link}"
            if anchor:
                idents = re.findall(r"^::: (\S+)$", site[dest], re.M)
                if anchor not in idents:
                    owner = next((i for i in idents if anchor.startswith(i + ".")), None)
                    assert owner, f"{site_path}: {link}: no such object on {dest}"
                    member = mcp.target(collection, anchor)
                    assert member is not None and member.docstring, f"{site_path}: {link}: not rendered"
            checked += 1
    assert checked > 1000
    # and back: the area pages link to their classes' pages
    assert "](../classes/fittedvar.md)" in area["api/var.md"]
    assert "](../classes/index.md)" in area["api/index.md"]
    for site_path, text in area.items():
        for link in _targets(text):
            if link.startswith("../classes/"):
                assert posixpath.normpath(posixpath.join("api", link.partition("#")[0])) in pages, link


def test_the_navigation_lists_the_index_and_the_families(written):
    pages, nav = written
    assert nav[0] == {"Overview": "classes/index.md"}
    listed = [p for item in nav for v in item.values() for p in ([v] if isinstance(v, str) else
                                                                  [x for d in v for x in d.values()])]
    families = {p for p in pages if p.startswith("classes/family-")}
    assert set(listed) == {"classes/index.md", *families}
    assert {"Results", "Settings classes", "Connectors and catalogues", "Plugins"} <= {k for i in nav for k in i}
    index = pages["classes/index.md"]
    assert "- [`FittedVAR`](fittedvar.md)" in index
    assert re.search(r"of the \d+ public functions, methods and properties, \d+ have no return annotation", index)


def test_build_docs_site_puts_api_by_object_in_the_navigation(tmp_path):
    spec = importlib.util.spec_from_file_location("build_docs_site_nav", ROOT / "scripts" / "build_docs_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nav_file = tmp_path / "nav.json"
    nav_file.write_text('{"how_do_i": [], "help": [], "api": [{"Overview": "api/index.md"}], '
                        '"classes": [{"Overview": "classes/index.md"}]}', encoding="utf-8")

    class Config:
        nav = [{"Reference": [{"API by area": "api/index.md"}, {"API by object": "classes/index.md"}]}]

    module.NAV_FILE = nav_file
    out = module.on_config(Config).nav
    assert out[0]["Reference"] == [{"API by area": [{"Overview": "api/index.md"}]},
                                   {"API by object": [{"Overview": "classes/index.md"}]}]
