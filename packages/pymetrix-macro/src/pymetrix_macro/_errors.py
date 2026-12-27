"""Model errors with reason codes, on any pymetrix this plugin runs on.

pymetrix gave ``ModelError`` its ``code`` and ``details`` (``pymetrix.errors.MODEL_ERROR_CODES``) in the release after
0.1.0a31. A core from before that takes no keywords: ``ModelError(message, code=...)`` would raise ``TypeError``
instead of the error meant. ``model_error`` passes them when the installed core accepts them, and otherwise makes the
plain error and sets the same two attributes on it, so an application reading ``exc.code`` and ``exc.details`` gets
them either way (on the older core they are not pickled with the error, and the core's own errors have no code).
"""

from __future__ import annotations

from typing import Any

from pymetrix import ModelError

__all__ = ["model_error"]


def model_error(message: str, *, code: str, details: dict[str, Any] | None = None) -> ModelError:
    """``ModelError(message, code=code, details=details)``, or on a core whose ``ModelError`` takes no keywords, the
    plain error with ``code`` and ``details`` set as attributes. Raise what it returns."""
    try:
        return ModelError(message, code=code, details=details)
    except TypeError:  # a core from before reason codes
        exc = ModelError(message)
        exc.code = code  # type: ignore[attr-defined]
        exc.details = dict(details or {})  # type: ignore[attr-defined]
        return exc
