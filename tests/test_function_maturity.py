"""Maturity tiers on functions and recorded calls (pymetrix._maturity; extension API 1.24; docs/design/beta-plan.md,
decision 5): ``@maturity`` sets the tier a class declares with ``maturity: ClassVar[str]``, adds it to the docstring,
and works above or below ``@api``."""

from __future__ import annotations

import inspect
from typing import ClassVar

import pytest

from pymetrix._api import API_CALLS, api
from pymetrix._maturity import MATURITY, TIERS, maturity, tier_of
from pymetrix.errors import SpecificationError


def test_the_tier_is_set_and_shown_in_the_docstring():
    @maturity("experimental")
    def f(x):
        """A function.

        What it does.
        """
        return x

    assert f.maturity == "experimental" and tier_of(f) == "experimental" and f(2) == 2
    assert inspect.getdoc(f).endswith(f"\n\nMaturity: experimental ({MATURITY['experimental']}).")
    assert inspect.getdoc(f).startswith("A function.\n\nWhat it does.")
    assert maturity("experimental")(f).__doc__.count("Maturity:") == 1  # twice: one line

    @maturity("stable")
    def g():
        pass

    assert g.__doc__ == f"Maturity: stable ({MATURITY['stable']})."


@pytest.mark.parametrize("above", [True, False])
def test_it_works_above_or_below_api(above):
    name = f"test_maturity:f_{'above' if above else 'below'}"

    def f(x=1):
        """F."""
        return x

    try:
        g = maturity("beta")(api(name)(f)) if above else api(name)(maturity("beta")(f))
        assert tier_of(g) == "beta" and "Maturity: beta" in g.__doc__
    finally:
        API_CALLS.pop(name, None)


def test_an_unknown_tier_is_refused():
    with pytest.raises(SpecificationError, match="stable"):
        maturity("alpha")


def test_classes_and_untiered_objects():
    class Tiered:
        maturity: ClassVar[str] = "stable"

    class Wrong:
        maturity: ClassVar[str] = "solid"

    assert tier_of(Tiered) == "stable" and tier_of(Wrong) == "" and tier_of(len) == "" and tier_of(3) == ""
    assert TIERS == ("experimental", "beta", "stable")


def test_plugins_reach_it_through_the_extension_api():
    from pymetrix import extension
    from pymetrix.plugins import API

    assert extension.maturity is maturity and "maturity" in extension.__all__
    assert tuple(map(int, API.split("."))) >= (1, 23)
