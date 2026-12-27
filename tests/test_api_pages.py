"""The API pages of the documentation site (scripts/make_api_pages.py): every public name has a docstring and is on an
API page, each page's identifiers are found in the source by griffe's static analysis (as mkdocstrings finds them when
MkDocs builds the site), and the API reference's rows link to the pages.

The public names are ``pymetrix.__all__``, the ``__all__`` of the public modules (``pymetrix._public.PUBLIC_MODULES``:
the extension API's stable modules and the modules users are taught) and each first-party plugin's ``__all__`` (a plugin that is not installed is skipped).
``UNDOCUMENTED`` lists the objects without a docstring today, by where they are defined; it only shrinks: a test fails
when one of them gets its docstring, so that it comes off the list."""

from __future__ import annotations

import glob
import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_DATACLASS = "a dataclass with no docstring of its own (Python's generated signature is not one)"
_FUNCTION = "a function with no docstring"
# objects with no docstring yet (by where they are defined) -> why; give one a docstring and take it off the list
UNDOCUMENTED: dict[str, str] = {
    **dict.fromkeys((
        "pymetrix.commands.registry.CommandInfo", "pymetrix.data.axes.CodeList", "pymetrix.data.axes.EntityAxis",
        "pymetrix.data.axes.TimeAxis", "pymetrix.data.dataset.Dataset", "pymetrix.disaggregation.FittedDisaggregation",
        "pymetrix.estimation.equation.Term", "pymetrix.estimation.families.Gaussian", "pymetrix.estimation.families.Logit",
        "pymetrix.estimation.families.Poisson", "pymetrix.estimation.families.Probit",
        "pymetrix.estimation.fitted.FittedEquation", "pymetrix.estimation.params.PointEstimate",
        "pymetrix.estimation.priors.Normal", "pymetrix.estimation.priors.Uniform", "pymetrix.factors.FittedPCA",
        "pymetrix.figures.Histogram", "pymetrix.figures.Line", "pymetrix.figures.Scatter", "pymetrix.forms.FieldSpec",
        "pymetrix.metadata.DatasetMeta", "pymetrix.midas.FittedMIDAS", "pymetrix.models.model.Model",
        "pymetrix.models.solution.Solution", "pymetrix.output.Table", "pymetrix.spectral.FittedARFIMA",
        "pymetrix.stats.base.TestResult", "pymetrix.var.FittedVAR", "pymetrix.vecm.FittedVECM",
        "pymetrix_guide.casestudy.CaseStudy"), _DATACLASS),
    "pymetrix.commands.session.Session": "a class with no docstring",
    "pymetrix.metadata.Adjustment": "an enumeration with no docstring",
    "pymetrix.metadata.Prices": "an enumeration with no docstring",
    **dict.fromkeys(("pymetrix.estimation.params.point", "pymetrix.help.add_topic", "pymetrix.plugins.registry",
                     "pymetrix.views._frame_table"), _FUNCTION),
}


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_api_pages

    return make_api_pages


@pytest.fixture(scope="module")
def pages(script):
    return script.all_pages()


def _core_names() -> dict[str, tuple[object, str]]:
    """pymetrix's public names: ``module.name`` -> (object, module)."""
    import pymetrix
    from pymetrix._public import PUBLIC_MODULES

    out = {}
    for module_name in ("pymetrix", *(m for m in PUBLIC_MODULES if m != "pymetrix")):
        module = importlib.import_module(module_name)
        for n in getattr(module, "__all__", ()) if module is not pymetrix else pymetrix.__all__:
            out[f"{module_name}.{n}"] = (getattr(module, n), module_name)
    return out


def _plugin_names(script) -> dict[str, tuple[object, str]]:
    """The installed first-party plugins' public names: ``module.name`` -> (object, module)."""
    out = {}
    for p in script.plugin_packages():
        if importlib.util.find_spec(p["module"]) is None:
            continue
        try:
            module = importlib.import_module(p["module"])
        except ImportError:  # a library the plugin needs is missing here
            continue
        for n in module.__all__:
            out[f"{p['module']}.{n}"] = (getattr(module, n), p["module"])
    return out


def _undocumented(obj) -> bool:
    """A class, function or module without a docstring of its own. Constants (and other instances) are documented by
    the page that lists them, not by a docstring."""
    if not (inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismodule(obj) or inspect.isbuiltin(obj)):
        return False
    doc = obj.__doc__
    if not isinstance(doc, str) or not doc.strip():
        return True
    return inspect.isclass(obj) and doc.startswith(obj.__name__ + "(")  # a dataclass's generated signature


def test_every_public_name_has_a_docstring(script):
    names = {**_core_names(), **_plugin_names(script)}
    missing: dict[str, list[str]] = {}
    for key, (obj, module) in names.items():
        if _undocumented(obj):
            path, _ = script.object_path(obj, module, key.rpartition(".")[2])
            missing.setdefault(path, []).append(key)
    new = {p: n for p, n in missing.items() if p not in UNDOCUMENTED}
    assert not new, ("public names without a docstring (write one; the API pages show it):\n"
                     + "\n".join(f"  {p}: {', '.join(n)}" for p, n in sorted(new.items())))
    found = {p for p in UNDOCUMENTED if p.split(".")[0] == "pymetrix" or p.split(".")[0] in
             {k.split(".")[0] for k in names}}
    documented = sorted(p for p in found if p not in missing)
    assert not documented, f"these have a docstring now: take them off UNDOCUMENTED: {documented}"


def test_every_public_name_is_on_an_api_page(script, pages):
    on_pages = {e.path for p in pages for e in p.entries}
    absent = []
    for key, (obj, module) in _core_names().items():
        path, _ = script.object_path(obj, module, key.rpartition(".")[2])
        if path not in on_pages:
            absent.append(f"{key} ({path})")
    plugins = {p.plugin["module"]: p for p in pages if p.plugin}
    for key, (obj, module) in _plugin_names(script).items():
        name = key.rpartition('.')[2]
        # a name imported from its submodule of the same name is given by its full path (make_api_pages)
        if f"{module}.{name}" not in on_pages and f"{module}.{name}.{name}" not in on_pages:
            absent.append(key)
    assert not absent, "public names on no API page:\n" + "\n".join(absent)
    for module, page in plugins.items():
        assert page.plugin["install"] and page.title.replace("-", "_") == module


def test_the_plugins_names_on_their_pages_are_their_all(script):
    """A plugin's page is written from its ``__all__`` as its source has it (the plugin need not be installed to
    build the site): the same list as the installed plugin's."""
    checked = 0
    for p in script.plugin_packages():
        try:
            module = importlib.import_module(p["module"])
        except ImportError:
            continue
        assert sorted(p["names"]) == sorted(module.__all__), p["module"]
        checked += 1
    if not checked:
        pytest.skip("no first-party plugin is installed")


def test_there_is_a_page_per_area_and_per_plugin(script, pages):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_capabilities

    keys = {p.key for p in pages}
    plugins = {p.plugin["module"] for p in pages if p.plugin}
    core_groups = {k for k, g in make_capabilities.GROUPS.items()
                   if not all(m.split(".")[0] in plugins for m in g.modules)}  # "finance" is the finance plugin's
    assert core_groups <= keys and "finance" not in core_groups
    assert {f"plugin-{d.name.removeprefix('pymetrix-')}" for d in (ROOT / "packages").iterdir()
            if (d / "pyproject.toml").is_file()} <= keys
    written: dict[str, str] = {}
    nav, anchors = script.write_pages(written.__setitem__)
    assert set(written) == {"api/index.md", *(p.site_path for p in pages)}
    var = written["api/var.md"]
    assert "::: pymetrix.var.FittedVAR\n" in var and "## Results" in var and "../help/var.md" in var
    assert anchors["VAR"] == "api/var.md#pymetrix.var.VAR"
    assert anchors["pymetrix_finance.copula"].startswith("api/plugin-finance.md#")
    assert "pip install" in written["api/plugin-finance.md"]
    assert "- Finance (plugin): [pymetrix-finance](plugin-finance.md)" in written["api/index.md"]


def test_the_identifiers_are_found_by_static_analysis(pages):
    """What mkdocstrings does when MkDocs builds the site: each identifier, found by griffe in the source (src/ and
    packages/*/src, nothing imported), its aliases resolved. A name defined in a way griffe does not read (``A, B =
    1, 2``) fails here."""
    griffe = pytest.importorskip("griffe")
    loader = griffe.GriffeLoader(search_paths=[str(ROOT / "src"), *glob.glob(str(ROOT / "packages" / "*" / "src"))])
    for top in sorted({e.path.split(".")[0] for p in pages for e in p.entries}):
        loader.load(top)
    failed = []
    for p in pages:
        for e in p.entries:
            try:
                obj = loader.modules_collection.get_member(e.path)
                if obj.is_alias:
                    obj.final_target  # noqa: B018 - resolves the alias, or raises
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{p.site_path}: {e.path}: {type(exc).__name__}: {exc}")
    assert not failed, "\n".join(failed)


def test_the_api_reference_links_its_names_to_the_api_pages():
    spec = importlib.util.spec_from_file_location("build_docs_site", ROOT / "scripts" / "build_docs_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    anchors = {"VAR": "api/var.md#pymetrix.var.VAR", "AddToDataset": "api/extension.md#x.AddToDataset"}
    text = ("| `VAR` | `VAR(lags=1)` | FittedVAR |\n"
            "| Data → Add results to dataset… | `AddToDataset` | source |\n"
            "| `nothing` | x |\n"
            "`VAR` in prose")
    out = module.link_api_names(text, anchors, "reference/reference.md").split("\n")
    assert out[0] == "| [`VAR`](../api/var.md#pymetrix.var.VAR) | `VAR(lags=1)` | FittedVAR |"
    assert out[1] == "| Data → Add results to dataset… | [`AddToDataset`](../api/extension.md#x.AddToDataset) | source |"
    assert out[2:] == ["| `nothing` | x |", "`VAR` in prose"]
