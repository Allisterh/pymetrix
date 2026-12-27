"""Replication: Train and Croissant's logit and mixed logit exercises (examples/replications/train_croissant_logit.ipynb).

Against mlogit's output as the exercise vignettes print it (data/published/train_croissant_logit.json):

- Heating systems (900 Californian houses): the conditional logit on installation and operating cost, with and
  without alternative constants, to a unit in the seventh decimal printed for coefficients and standard errors (one
  constant differs from mlogit's by 3e-8, the optimizers' convergence), and two likelihood-ratio tests to half a unit
  in the third.
- Electricity suppliers (Huber and Train's 361 respondents, 4,308 experiments): the panel mixed logit with six normal
  coefficients and 100 Halton draws. Its estimates depend on the draws, and mlogit's are not documented beyond
  "defaults", so each published value is checked against pymetrix's estimates on ten scrambled Halton sequences of
  100 draws: within three of their standard deviations of their mean (slow: ten fits).

The data ship in R's mlogit (GPL), so they are not kept here: the notebook downloads them from CRAN into
~/.cache/pymetrix/replications/cran/ (pinned by SHA-256), and these tests read them from there, never from the
network, and are skipped without them. The .rda reader itself is tested offline on a file built here.
"""

import bz2
import importlib.util
import struct

import numpy as np
import pandas as pd
import pytest

from _replications import FOLDER, gallery
from pymetrix import Dataset, choice_logit, mixed_logit

_spec = importlib.util.spec_from_file_location("replication_cran", FOLDER / "cran.py")
cran = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cran)


def _rda(frame_name: str, numbers: list[float], codes: list[int], levels: list[str]) -> bytes:
    """A version-3 .rda file holding one data frame (a double column x and a factor f), serialized by hand."""
    def i(*values): return struct.pack(f">{len(values)}i", *values)
    def string(text): return i(0x00040009, len(text)) + text.encode()
    def strings(items): return i(0x10, len(items)) + b"".join(string(t) for t in items)
    def tagged(tag, value, more):
        return i(0x402) + i(1) + string(tag) + value + more
    nil = i(254)
    factor = (i(0x30D, len(codes), *codes) + tagged("levels", strings(levels), tagged("class", strings(["factor"]), nil)))
    double = i(14, len(numbers)) + struct.pack(f">{len(numbers)}d", *numbers)
    attributes = tagged("names", strings(["x", "f"]), tagged("class", strings(["data.frame"]),
                        tagged("row.names", i(13, 2, -(2**31), -len(numbers)), nil)))
    frame = i(0x313, 2) + double + factor + attributes
    body = b"RDX3\nX\n" + i(3, 0x40400, 0x30500, 5) + b"UTF-8" + tagged(frame_name, frame, nil)
    return bz2.compress(body)


def test_the_rda_reader():
    frames = cran.read_rda(_rda("demo", [1.5, -2.0, 3.25], [2, 1, 2], ["low", "high"]))
    frame = frames["demo"]
    assert list(frame.columns) == ["x", "f"] and frame["x"].tolist() == [1.5, -2.0, 3.25]
    assert frame["f"].astype(str).tolist() == ["high", "low", "high"]
    with pytest.raises(ValueError, match="not an .rda file"):
        cran.read_rda(bz2.compress(b"something else"))


def test_the_rda_reader_refuses_what_it_should_not_read(monkeypatch):
    """The reader only parses: truncated, garbled or oversized files, and R objects other than data (here a
    function), are refused with a ValueError, never read past the end, run or left to crash."""
    good = bz2.decompress(_rda("demo", [1.5, -2.0, 3.25], [2, 1, 2], ["low", "high"]))
    for cut in range(8, len(good), 7):  # every truncation
        with pytest.raises(ValueError):
            cran.read_rda(bz2.compress(good[:cut]))
    with pytest.raises(ValueError, match="truncated or garbled"):
        cran.read_rda(_rda("demo", [1.0], [1], ["a"])[:-20])  # a cut compressed stream
    rng = np.random.default_rng(0)
    for _ in range(200):  # garbled bytes after the header: refused or read, never another error
        body = bytearray(good)
        for at in rng.integers(20, len(body), 3):
            body[at] = int(rng.integers(0, 256))
        try:
            cran.read_rda(bytes(body))
        except ValueError:
            pass
    closure = b"RDX3\nX\n" + struct.pack(">4i", 3, 0x40400, 0x30500, 5) + b"UTF-8" + struct.pack(">i", 0x402) + \
        struct.pack(">ii", 1, 0x40009) + struct.pack(">i", 1) + b"f" + struct.pack(">i", 3)  # a function (CLOSXP)
    with pytest.raises(ValueError, match="type 3"):
        cran.read_rda(closure)
    monkeypatch.setattr(cran, "RDA_MAX_BYTES", 100)
    with pytest.raises(ValueError, match="larger than 100 bytes"):
        cran.read_rda(bz2.compress(good + bytes(200)))


@pytest.fixture(scope="module")
def heating():
    if not cran.available("heating"):
        pytest.skip("Train's heating data are not downloaded: run the notebook (they ship in mlogit, GPL)")
    return Dataset.from_frame(cran.heating(), entity=["case", "alt"])


@pytest.fixture(scope="module")
def electricity():
    if not cran.available("electricity"):
        pytest.skip("the electricity-supplier data are not downloaded: run the notebook (they ship in mlogit, GPL)")
    return Dataset.from_frame(cran.electricity(), entity=["chid", "alt"])


def _within_a_unit(published: dict, ours: dict, decimals: int) -> bool:
    return bool(gallery.compare(published, ours)["difference"].abs().max() <= 10.0**-decimals)


@pytest.mark.reference("choice_logit", ref="mlogit as printed in Train and Croissant's exercise 1 (heating systems)",
                       what="conditional logit without and with alternative constants: coefficients, standard errors, "
                            "two likelihood-ratio tests",
                       tol="a unit in the 7th decimal for estimates, half a unit in the 3rd for the tests")
def test_heating_logits(heating):
    published = gallery.published("train_croissant_logit")["heating"]
    costs = choice_logit(heating, "choice", ["ic", "oc"])
    ref = published["costs"]
    assert _within_a_unit(ref["values"], costs.params.as_dict(), ref["decimals"])
    assert _within_a_unit(ref["standard_errors"], dict(zip(costs.params.names, costs.params.se)), ref["decimals"])

    frame = cran.heating()
    frame["lcc"] = frame["ic"] + frame["oc"] / 0.12
    lifecycle = choice_logit(Dataset.from_frame(frame, entity=["case", "alt"]), "choice", ["lcc"])
    lr = 2 * (costs.stats["loglike"] - lifecycle.stats["loglike"])
    assert lr == pytest.approx(published["lr_discount_rate_12_percent"]["value"], abs=0.0005)

    constants = choice_logit(heating, "choice", ["ic", "oc"], alternative_constants=True, base="hp")
    ref = published["constants"]
    assert _within_a_unit(ref["values"], constants.params.as_dict(), ref["decimals"])
    assert _within_a_unit(ref["standard_errors"], dict(zip(constants.params.names, constants.params.se)), ref["decimals"])

    income = choice_logit(heating, "choice", ["oc", "ic"], alternative_constants=True, base="hp", case_variables=["income"])
    lr = 2 * (income.stats["loglike"] - constants.stats["loglike"])
    assert lr == pytest.approx(published["lr_income_effects"]["value"], abs=0.0005)
    assert len(income.params.names) - len(constants.params.names) == published["lr_income_effects"]["df"]


@pytest.mark.slow
@pytest.mark.reference("mixed_logit", ref="mlogit as printed in Train and Croissant's exercise 3 (electricity suppliers)",
                       what="panel mixed logit, six normal coefficients, 100 Halton draws: means and standard deviations",
                       tol="within 3 simulation standard deviations (pymetrix on ten scrambled Halton sequences)")
def test_electricity_mixed_logit(electricity):
    published = gallery.published("train_croissant_logit")["electricity"]
    attributes = list(cran.ELECTRICITY_ATTRIBUTES)
    estimates = pd.DataFrame([
        mixed_logit(electricity, "choice", attributes, random={x: "normal" for x in attributes}, panel="id",
                    draws=published["draws"], draw_type="scrambled_halton", seed=seed).params.as_dict()
        for seed in range(10)])
    z = (pd.Series(published["values"]) - estimates.mean()) / estimates.std()
    assert z.abs().max() < 3, z
    assert np.all(np.sign(estimates.mean()[list(published["values"])]) == np.sign(pd.Series(published["values"])))
