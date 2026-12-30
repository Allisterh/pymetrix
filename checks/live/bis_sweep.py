"""Every BIS dataflow, through pymetrix: the weekly ``bis`` check reads one series of one dataflow (the policy rates);
this sweep lists all of the BIS's dataflows and, for each, reads its structure, finds a series that has data, and reads
that series' last observations, as a user of Data → Get data… or ``Dataset.read("sdmx://BIS/...")`` would.

A series that has data is found one dimension at a time with SDMX's availability query
(``availableconstraint/{flow}/{key}/all/{dimension}``): the codes of the first dimension that some series has, one of
them chosen (a preferred one, monthly and the United States, when it is there), then the next dimension's codes given
that choice, and so on, so a few small requests find a key with data even in the dataflows with millions of series.

The sweep reports every dataflow, and fails when any of them fails, naming each with the step it stopped at
(``structure``, ``key`` or ``read``) and why. Nothing runs on import; ``providers.py`` has the check.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from livecheck import CheckFailed

BASE = "https://stats.bis.org/api/v1"

# the code chosen for a dimension when it has data: a monthly or quarterly series for the United States (or the world)
PREFERRED = {
    "FREQ": ("M", "Q", "A", "D", "W", "H"),
    "REF_AREA": ("US", "5J", "XM", "GB", "JP"),
    "L_REP_CTY": ("US", "5A", "GB"),
    "BORROWERS_CTY": ("US", "3P", "GB"),
    "ISSUER_RES": ("US", "3P", "GB"),
}
OBSERVATIONS = 3  # read the last few observations: enough to see numbers, little to download


@dataclass
class FlowResult:
    flow: str
    title: str
    step: str = ""  # the step it stopped at (structure, key, read); empty when every step passed
    message: str = ""

    @property
    def ok(self) -> bool:
        return not self.step


def _web(url: str) -> bytes:
    from pymetrix.ext import connectors

    return connectors._get(url)  # pymetrix's own transport: its User-Agent, limits, and the live check's recorder


def list_flows(get: Callable[[str], bytes] = _web) -> list[tuple[str, str]]:
    """The BIS's dataflows as pymetrix lists them (Data → Get data…): (ID, title), in the BIS's order."""
    from pymetrix.ext.connector_search import SdmxSearch

    found = SdmxSearch().dataflows("BIS", lambda url, kind: get(url))
    return [(info.code.split("/", 1)[1], info.title) for info in found]


def dimension_ids(flow: str) -> list[str]:
    """The dataflow's dimensions in key order, from its structure as pymetrix reads it."""
    from pymetrix import catalogues

    dims = catalogues.catalogue("sdmx").dimensions(f"BIS/{flow}")
    return [str(d.id) for d in dims]


def available_codes(xml: bytes, dimension: str) -> list[str]:
    """The codes an SDMX availability answer (a ContentConstraint's cube region) gives for ``dimension``."""
    from pymetrix.ext import safe_xml

    root = safe_xml.fromstring(xml, "the BIS's availability answer")
    codes: list[str] = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] == "KeyValue" and element.attrib.get("id", "").upper() == dimension.upper():
            codes += [(v.text or "").strip() for v in element if v.tag.rsplit("}", 1)[-1] == "Value"]
    return [c for c in codes if c]


def _choose(dimension: str, codes: Sequence[str]) -> str:
    for code in PREFERRED.get(dimension.upper(), ()):
        if code in codes:
            return code
    return sorted(codes)[0]


def find_key(flow: str, dims: Sequence[str], get: Callable[[str], bytes] = _web) -> str:
    """A series key of ``flow`` that has data: each dimension's code chosen among those available given the ones
    before it."""
    chosen: list[str] = []
    for i, dim in enumerate(dims):
        key = ".".join(chosen + [""] * (len(dims) - i)) if len(dims) > 1 else "all"
        codes = available_codes(get(f"{BASE}/availableconstraint/{flow}/{key or 'all'}/all/{dim}?mode=available"), dim)
        if not codes:
            raise CheckFailed(f"no available codes for {dim} given {'.'.join(chosen) or 'nothing chosen'}")
        chosen.append(_choose(dim, codes))
    return ".".join(chosen)


def read_series(flow: str, key: str) -> str:
    """Read the series through ``Dataset.read`` and check that it is a time series with numbers."""
    from pymetrix import Dataset

    data = Dataset.read(f"sdmx://BIS/{flow}/{key}?lastNObservations={OBSERVATIONS}")
    if getattr(data, "kind", None) != "time_series":
        raise CheckFailed(f"expected a time series, got {getattr(data, 'kind', type(data).__name__)}")
    names = list(data.names)
    if not names:
        raise CheckFailed("no series")
    values = []
    for v in data.frame[names[0]]:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise CheckFailed(f"{v!r} is not a number") from None
        if not math.isnan(x):
            values.append(x)
    if not values:
        raise CheckFailed("no values")
    return f"{len(data.frame)} periods to {data.frame.index[-1]}"


def sweep_flow(flow: str, title: str, *, dims: Callable[[str], list[str]] = dimension_ids,
               key: Callable[[str, Sequence[str]], str] = find_key,
               read: Callable[[str, str], str] = read_series) -> FlowResult:
    result = FlowResult(flow, title)
    step = "structure"
    try:
        ids = dims(flow)
        if not ids:
            raise CheckFailed("no dimensions")
        step = "key"
        series = key(flow, ids)
        step = "read"
        result.message = f"{series}: {read(flow, series)}"
    except Exception as exc:  # noqa: BLE001 - each dataflow's failure is reported, and the sweep goes on
        result.step = step
        result.message = " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
    return result


def summarise(results: Sequence[FlowResult]) -> str:
    """The check's message: how many dataflows were read, or (raised) which failed, at which step and why."""
    failed = [r for r in results if not r.ok]
    if not results:
        raise CheckFailed("the BIS listed no dataflows")
    if failed:
        listed = "; ".join(f"{r.flow} ({r.step}: {r.message})" for r in failed)
        raise CheckFailed(f"{len(failed)} of {len(results)} BIS dataflows failed: {listed}")
    return f"all {len(results)} BIS dataflows: structure, a series with data, and its last observations read"


def sweep(flows: Callable[[], list[tuple[str, str]]] = list_flows, **steps: Any) -> str:
    """The check: every dataflow swept, one line each printed to the job's log."""
    results = []
    for flow, title in flows():
        result = sweep_flow(flow, title, **steps)
        print(f"  {'ok' if result.ok else 'FAILED at ' + result.step:20} {flow}: {result.message}", flush=True)
        results.append(result)
    return summarise(results)
