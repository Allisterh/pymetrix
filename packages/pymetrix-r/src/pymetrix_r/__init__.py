"""pymetrix-r: R scripts into pymetrix (docs/design/r-translator.md).

An R script is translated into three things, from one reading of it, on core's translation framework
(``pymetrix.translation``, extension API 1.11): a readable pymetrix script, each R line as a comment above what it
became; a report with a row per line (translated, translated with a note, left out, or error, each with its
reason); and the same work as recorded steps in a session. No R is needed: the plugin parses R itself.

    from pymetrix_r import translate_r

    t = translate_r("analysis.R", data={"wages.csv": "C:/work/wages.csv"})
    print(t.script)           # Python that uses pymetrix's public API
    t.report.summary()        # a Table: line, status, R, Python, reason
    out = t.run(session)      # steps mode: each data and estimation statement a recorded step

From the command line: ``python -m pymetrix_r analysis.R`` prints the script, ``--report`` the report.

Phase 1 covers reading data (read.csv, readr, readxl, haven's read_dta), dplyr's verbs and base R's subsetting,
``lm`` and ``glm`` with ``summary``, sandwich's covariances in ``coeftest``, ``fixest::feols``, ``plm``, ``ts`` and
``window``, tseries' and urca's ADF and KPSS tests, and ``vars``' VAR, ``irf`` and ``fevd``. Control flow and
functions (phase 3) and the app's dialog are later; what is not translated is reported, line by line.
"""

from __future__ import annotations

from pymetrix.extension import PluginInfo

from ._version import __version__

# the tier of this plugin's public names that state none of their own: R scripts (docs/features.md)
__maturity__ = "experimental"

PLUGIN = PluginInfo(
    name="pymetrix-r",
    version=__version__,
    api="1.13",  # the oldest it works with: register_reader and sniff_data_file (1.13)
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="R scripts translated into readable pymetrix scripts, with a report on every line and the same work as "
                "recorded steps; no R needed",
)

from .parse import Program, RParseError, parse_r  # noqa: E402
from .translate import ATTACHMENTS, FIXEST_VCOV, LANGUAGE, RECORDED_BY, RTranslation, translate_r  # noqa: E402

_registered = False


def read_dta(path: str, *, time: str | None = None, entity: object = None, freq: str | None = None, start: str | None = None,
             **kw: object) -> object:
    """A Stata file (.dta), read by pandas with its numbers kept as numbers (value labels are not applied, as haven's
    ``read_dta`` keeps the codes); ``time``, ``entity``, ``start`` and ``freq`` as for a CSV file."""
    import pandas as pd

    from pymetrix import Dataset

    kw.setdefault("convert_categoricals", False)
    frame = pd.read_stata(path, **kw)
    return Dataset.from_frame(frame, time=time, entity=entity, freq=freq, start=start, source=f"file {path}")


def register() -> None:
    """The entry point (``pymetrix.plugins``, ``pymetrix.io``): ``.dta`` files read through ``read_dta`` and the help
    topic. Importing the package registers them too; a second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    from pymetrix.extension import plugin_context
    from pymetrix.extension import register_reader

    with plugin_context(PLUGIN):
        register_reader(".dta", read_dta)
    from . import app  # noqa: F401 - the help topic


register()

__all__ = ["ATTACHMENTS", "FIXEST_VCOV", "LANGUAGE", "PLUGIN", "Program", "RECORDED_BY", "RParseError", "RTranslation",
           "__version__", "parse_r", "read_dta", "register", "translate_r"]
