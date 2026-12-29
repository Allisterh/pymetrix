"""Which modules are public: the one list the documentation, the API pages and the tests read (docs/design/beta-plan.md,
decision 2; GOVERNANCE.md, Decided 8).

A module is public when it is listed here, and its public names are its ``__all__``. Anything else is internal, whether
or not its name starts with ``_``: it may change in any release. The list has two parts:

- ``pymetrix.extension.STABLE``, the public modules for plugins, which a plugin may import from (called "stable" for
  that reason, not for a maturity tier);
- ``USER_MODULES``, the modules users are taught in the guide, the How do I pages and the course, besides those.

A name's tier (stable, beta or experimental) says what it promises; being public says that the promise applies.
"""

from __future__ import annotations

from .extension import STABLE

USER_MODULES = (
    "pymetrix.stats",  # tests, forecast evaluation and scores beyond the top level's
    "pymetrix.models",  # model systems, their solvers and scenarios
    "pymetrix.calls",  # recorded calls (the guide: reading and writing projects from programs)
    "pymetrix.codec",  # encoding and decoding values for projects
    "pymetrix.saved",  # saved results
    "pymetrix.build",  # the build a result or project was made with
    "pymetrix.estimation.priors",  # prior distributions
    "pymetrix.nowcast",  # the ragged edge and combinations
    "pymetrix.sensitivity",  # what a specification grid records
    "pymetrix.report",  # reports and their templates
    "pymetrix.testing",  # checks for courses, case studies and plugins
    "pymetrix.exercises",  # exercise packs
    "pymetrix.io",  # reading and writing files and data stores, and reading part of a large Parquet file
)

PUBLIC_MODULES = (*STABLE, *USER_MODULES)

__all__ = ["PUBLIC_MODULES", "USER_MODULES"]
