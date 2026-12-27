"""Saved type names do not change when a class moves behind a lazy export.

Settings are saved as ``{"$type": "pymetrix:OLS", ...}`` for the classes ``pymetrix`` exports. Moving a name out of
``pymetrix/__init__.py``'s eager imports into a lazy stub (``pymetrix.__getattr__``, as the finance and seasonal
plugins' names are, and as the macro split will move its classes) must leave those names as they are: otherwise new
saves change type names silently, and a project saved after the move would not open in a pymetrix from before it.
"""

import dataclasses
import json

import pytest

import pymetrix
from pymetrix import OLS, Bootstrap
from pymetrix.codec import _CODECS, _find, decode, encode, type_name


def _exported_classes() -> list[tuple[str, type]]:
    out = []
    for name in pymetrix.__all__:
        obj = getattr(pymetrix, name, None)
        if isinstance(obj, type):
            out.append((name, obj))
    return out


def test_every_exported_class_saves_as_pymetrix_name_and_reads_back():
    classes = _exported_classes()
    assert len(classes) > 200  # the check covers the export list, not an empty one
    wrong, lost = [], []
    for name, cls in classes:
        saved = type_name(cls)
        if cls.__name__ == name and cls not in _CODECS and saved != f"pymetrix:{name}":
            wrong.append(f"{name}: {saved}")
        try:
            if _find(saved) is not cls:
                lost.append(f"{name}: {saved} reads back as another class")
        except Exception as exc:  # noqa: BLE001 - listed, not raised: every failure at once
            lost.append(f"{name}: {saved}: {exc}")
    assert not wrong, "exported classes saved under their module, not pymetrix:Name:\n" + "\n".join(wrong)
    assert not lost, "type names that do not read back:\n" + "\n".join(lost)


def test_exported_settings_round_trip_through_json():
    """Every exported settings class that can be made without arguments: saved as JSON, read back, saved again the same."""
    checked = 0
    for name, cls in _exported_classes():
        if not dataclasses.is_dataclass(cls):
            continue
        try:
            obj = cls()
        except Exception:  # noqa: BLE001 - needs arguments: covered by test_codec's examples
            continue
        try:
            value = encode(obj)
        except Exception:  # noqa: BLE001 - a result, not a setting: results are saved by reference
            continue
        assert value["$type"] == type_name(cls)
        again = decode(json.loads(json.dumps(value, allow_nan=False)))
        assert type(again) is cls and encode(again) == value, name
        checked += 1
    assert checked > 20


def _make_lazy(monkeypatch, name: str) -> type:
    """``name`` exported by ``pymetrix.__getattr__`` instead of ``pymetrix``'s own namespace, as a lazy stub does."""
    cls = getattr(pymetrix, name)
    before = pymetrix.__getattr__

    def lazy(attr):
        if attr == name:
            return cls
        return before(attr)

    monkeypatch.delattr(pymetrix, name)
    monkeypatch.setattr(pymetrix, "__getattr__", lazy)
    assert name not in pymetrix.__dict__ and getattr(pymetrix, name) is cls
    return cls


@pytest.mark.parametrize("name, example", [("OLS", lambda c: c(cov="hac", hac_lags=4)), ("Bootstrap", lambda c: c(draws=99))])
def test_a_lazily_exported_class_keeps_its_type_name(monkeypatch, name, example):
    eager = encode(example(getattr(pymetrix, name)))
    cls = _make_lazy(monkeypatch, name)
    assert type_name(cls) == f"pymetrix:{name}"
    obj = example(cls)
    value = encode(obj)
    assert value == eager  # saved exactly as when the name was imported eagerly
    assert decode(json.loads(json.dumps(value))) == obj  # and read back through the lazy name


def test_a_name_pymetrix_does_not_export_keeps_its_module(monkeypatch):
    """A class that only shares a name with an export, or that ``pymetrix`` forwards without listing it in
    ``__all__``, is saved under its own module, as before."""
    assert OLS is pymetrix.OLS and Bootstrap is pymetrix.Bootstrap

    @dataclasses.dataclass(frozen=True)
    class OLS_:  # noqa: N801
        pass

    OLS_.__name__ = "OLS"  # same name as an export, another class
    assert type_name(OLS_) == f"{__name__}:{OLS_.__qualname__}"


def test_plugin_names_forwarded_by_pymetrix_keep_their_module():
    finance = pytest.importorskip("pymetrix_finance")
    for name in pymetrix._FINANCE:
        cls = getattr(finance, name, None)
        if isinstance(cls, type) and name not in pymetrix.__all__:
            assert type_name(cls).startswith("pymetrix_finance"), name


def test_factor_model_is_the_cores_and_the_finance_one_is_the_plugins():
    """pymetrix.FactorModel is the core's factor analysis; pymetrix-finance's CAPM and Fama-French factor model is
    reached as pymetrix_finance.FactorModel only, so no name pymetrix hands on from the plugin is hidden by its own
    (docs/design/beta-plan.md, decision 16)."""
    from pymetrix.factors import FactorModel

    assert pymetrix.FactorModel is FactorModel
    assert not set(pymetrix._FINANCE) & set(vars(pymetrix)), "a finance name pymetrix forwards is hidden by a core name"
    finance = pytest.importorskip("pymetrix_finance")
    assert finance.FactorModel is not FactorModel and "FactorModel" not in pymetrix._FINANCE
