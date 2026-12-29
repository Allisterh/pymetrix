"""pymetrix's markers for the beta, from its extension API 1.24: ``maturity`` (a function's tier) and ``positional``
(the arguments a function or settings class takes by position; the rest warn when passed by position, and become
keyword-only in pymetrix 0.2). With an older pymetrix, which this plugin still supports, a tier is recorded all the
same and arguments are not checked."""

from __future__ import annotations

from typing import Any

try:
    from pymetrix.extension import maturity, positional
except ImportError:  # pymetrix before the extension API 1.24

    def maturity(tier: str) -> Any:  # type: ignore[no-redef]
        def mark(fn: Any) -> Any:
            fn.maturity = tier
            return fn

        return mark

    def positional(n: int | None = None) -> Any:  # type: ignore[no-redef]
        return lambda obj: obj


__all__ = ["maturity", "positional"]
