"""The dialogs' checks before OK: unknown series, indicators, datasets and frequencies are named before anything
runs, and the plugin's examples pass them."""

from pymetrix.commands import Session

from pymetrix_mixedfreq import example_countries, example_data, example_economy
from pymetrix_mixedfreq.app import FitAnnualTargetDFM, FitMixedFrequencyECM, FitMixedFrequencyRegression, FitMultiCountryBVAR


def _session() -> Session:
    s = Session()
    s.objects["annual"], s.objects["quarterly"] = example_data()
    s.objects["a2"], s.objects["q2"], _ = example_economy(years=12, indicators=3)
    s.objects["panel"] = example_countries(countries=3, years=8)
    return s


def test_the_examples_pass():
    s = _session()
    assert FitMixedFrequencyRegression("cons ~ income + remit", low="annual", high="quarterly", indicators="retail").validate(s) == []
    assert FitMixedFrequencyECM("cons ~ income", low="annual", high="quarterly", short_run="d(income) + d(remit)").validate(s) == []
    assert FitAnnualTargetDFM("cons, inv, gov", "x1, x2, x3", low="a2", high="q2", total="gdp").validate(s) == []
    assert FitMultiCountryBVAR("gdp, inflation", data="panel").validate(s) == []


def test_unknown_series_indicators_and_datasets():
    s = _session()
    assert FitMixedFrequencyRegression("cons ~ nope", low="annual", high="quarterly").validate(s) == ["no series 'nope' in quarterly"]
    assert FitMixedFrequencyRegression("gdp ~ income", low="annual", high="quarterly").validate(s) == ["no series 'gdp' in annual"]
    assert FitMixedFrequencyRegression("cons ~ income", low="annual", high="quarterly", indicators="zz").validate(s) == \
        ["no indicator 'zz' in quarterly"]
    assert FitMixedFrequencyRegression("cons ~ income", low="nodata", high="quarterly").validate(s) == \
        ["no dataset named 'nodata' for the low-frequency data"]
    assert "write the equation as y ~ x" in FitMixedFrequencyRegression("cons", low="annual", high="quarterly").validate(s)[0]
    assert FitMixedFrequencyECM("cons ~ income", low="annual", high="quarterly", short_run="d(zz)").validate(s) == \
        ["no series 'zz' in quarterly"]
    assert FitAnnualTargetDFM("cons, zz", "x1, x9", low="a2", high="q2").validate(s) == ["no series 'zz' in a2", "no indicator 'x9' in q2"]
    assert "no more factors than indicators" in FitAnnualTargetDFM("cons", "x1", low="a2", high="q2", factors=2).validate(s)[0]
    assert FitMultiCountryBVAR("gdp, zz", data="panel").validate(s) == ["no series 'zz' in panel"]


def test_frequencies():
    s = _session()
    swapped = FitMixedFrequencyRegression("cons ~ income", low="quarterly", high="annual").validate(s)
    assert any("should be less frequent than" in p for p in swapped), swapped
    same = FitAnnualTargetDFM("cons", "x1", low="a2", high="a2").validate(s)
    assert any("should be less frequent than" in p for p in same), same
    assert FitMultiCountryBVAR("cons", data="annual").validate(s)[0].startswith("annual is not a panel")
