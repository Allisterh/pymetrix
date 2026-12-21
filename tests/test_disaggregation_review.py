"""Review fixes on the disaggregation work (P2, P4-P8): averages refuse fits that aggregate differently, the dialog
sends soft constraints only for the methods that show the field, and a penalised fit's window has intervals."""

from __future__ import annotations

import pytest

import pymetrix as pm
from pymetrix.commands.disaggregation import Disaggregate
from pymetrix.errors import SpecificationError
from pymetrix.views import sections


@pytest.fixture(scope="module")
def data():
    macro = pm.Dataset.example("sample_macro")
    return macro, macro.to_freq("Y", how="sum").keep("c")


def test_an_average_refuses_fits_whose_aggregation_differs(data):
    macro, annual = data
    specs = [pm.TemporalDisaggregation("c ~ y", conversion="sum"), pm.TemporalDisaggregation("c ~ y", conversion="average")]
    with pytest.raises(SpecificationError, match="other low-frequency values"):
        pm.average_disaggregations(specs, annual, macro)


@pytest.mark.parametrize("method", ["sparse-chow-lin", "chow-lin-minrss", "cholette-dagum"])
def test_the_dialog_leaves_out_a_hidden_soft_value(method):
    cmd = Disaggregate(formula="c ~ y", low="annual", high="macro", method=method, soft=0.5)
    assert "soft" not in cmd._spec().__dict__.get("extra", {}) and getattr(cmd._spec(), "soft", None) in (None, 0, 0.0)


def test_the_dialog_keeps_a_shown_soft_value():
    cmd = Disaggregate(formula="c ~ y", low="annual", high="macro", method="chow-lin", soft=0.5)
    assert getattr(cmd._spec(), "soft", None) == 0.5


def test_a_penalised_fit_shows_intervals_with_the_coefficients_taken_as_known(data):
    macro, annual = data
    fit = pm.TemporalDisaggregation("c ~ y + i", penalty="ridge", rho=0.5, alpha=1.0).fit(annual, macro)
    assert "Intervals" in [s[0] for s in sections(fit)]
