"""The first-party plugins' ``_beta`` modules: ``maturity`` and ``positional`` from pymetrix's extension API (1.24), or,
with an older pymetrix, which the plugins still support (their floor is 0.1.0a31, with 1.22), stand-ins that record a
function's tier and check no arguments. The copies are the same file."""

from __future__ import annotations

import builtins
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPIES = sorted(ROOT.glob("packages/*/src/*/_beta.py"))


def test_the_copies_are_one_file():
    assert len(COPIES) >= 9
    assert len({p.read_text(encoding="utf-8") for p in COPIES}) == 1


def test_with_the_extension_api_they_are_pymetrixs_own():
    import pymetrix.extension as extension

    namespace: dict = {}
    exec(compile(COPIES[0].read_text(encoding="utf-8"), str(COPIES[0]), "exec"), namespace)
    assert namespace["maturity"] is extension.maturity and namespace["positional"] is extension.positional


def test_with_an_older_pymetrix_a_tier_is_recorded_and_nothing_is_checked(monkeypatch):
    real = builtins.__import__

    def older(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pymetrix.extension" and {"maturity", "positional"} & set(fromlist or ()):
            raise ImportError("cannot import name 'maturity' from 'pymetrix.extension'")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", older)
    namespace: dict = {}
    exec(compile(COPIES[0].read_text(encoding="utf-8"), str(COPIES[0]), "exec"), namespace)

    @namespace["maturity"]("experimental")
    @namespace["positional"](1)
    def f(a, b=0):
        return a + b

    assert f.maturity == "experimental" and f(1, 2) == 3  # no warning: an older pymetrix checks nothing
