"""The provenance of the plugin's results: what they were computed from and how (pymetrix's ``input_provenance``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

PLUGIN = "pymetrix-mixedfreq"


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def provenance(spec: Any, method: Mapping[str, Any], *, wraps: str, seed: int | None = None,
               converged: bool | None = None) -> Any:
    from pymetrix.extension import input_provenance

    spec = _plain(spec) if isinstance(spec, Mapping) else spec
    return input_provenance(spec, {"plugin": PLUGIN, **_plain(dict(method))}, wraps=wraps, seed=seed, converged=converged)
