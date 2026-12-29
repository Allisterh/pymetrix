"""A research lab book for pymetrix (``pymetrix-labbook``): an append-only, hash-chained record of the work, kept in
the project and checked by ``verify``. See pymetrix's docs/design/research-audit.md.

Installed, it records every session (scripts, notebooks, the app, the MCP server) with no further set-up: each step
run, failed, cancelled, undone or removed, and each project opened or saved. ``verify(path)``, or
``pymetrix-labbook verify project.pymx`` at a command line, checks the chain, the save log, the steps and a replay.
``export_submission``, ``declare_output`` and ``verify_submission`` tie a publication deposit's tables and figures to
the workfile and check them (``pymetrix-labbook verify-submission``); ``compare_submissions`` compares two deposits
(``pymetrix-labbook compare-submissions``); ``preview_submission`` lists what an export would write, writing nothing;
``export_review_bundle`` writes one zip a referee can check offline (``pymetrix-labbook review-bundle``). Each open
and save records the session's environment; ``open_project(path, author=...)``, ``declare_author``,
``acknowledge_handover``, ``declare_environment``, ``declare_branches`` and ``declare_external_step`` record who took
over the work and what ran outside it, and ``compare_runs`` compares two runs criterion by criterion. ``brief``,
``note`` and ``objective`` record the project's scope and objectives before the work, the reasoning behind choices,
and what each step addresses.
"""

from __future__ import annotations

from ._version import __version__

# the tier of this plugin's public names that state none of their own: the research audit's first stage (docs/design/research-audit.md)
__maturity__ = "experimental"
from pymetrix.extension import PluginInfo, SessionObserver

PLUGIN = PluginInfo(
    name="pymetrix-labbook",
    version=__version__,
    api="1.15",  # the oldest it works with: require (1.13) and open_archive (1.15)
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="A research lab book: an append-only, hash-chained record of every step, kept in the project and "
                "verified by replay",
)

from .brief import brief, commit_brief, current_brief, note, objective, reveal_brief, skip_brief  # noqa: E402
from .chain import Chain, ChainProblem  # noqa: E402
from .plan import current_plan, lock_plan  # noqa: E402
from .tried import specification_curve, tried  # noqa: E402
from .recorder import fingerprint, lab_book, observe  # noqa: E402
from .verify import Verification, verify  # noqa: E402
from .submission import (  # noqa: E402
    Inventory,
    SubmissionPreview,
    SubmissionVerification,
    declare_output,
    export_submission,
    preview_submission,
    verify_submission,
)
from .environment import (  # noqa: E402
    acknowledge_handover,
    current_environment,
    declare_author,
    declare_branches,
    declare_environment,
    declare_external_step,
    open_project,
)
from .compare import Comparison, Run, compare_runs  # noqa: E402
from .submission_compare import SubmissionComparison, compare_submissions  # noqa: E402
from .bundle import ReviewBundle, export_review_bundle  # noqa: E402

_registered = False


def register() -> None:
    """The entry point: register the observer that writes the lab book (once)."""
    global _registered
    if _registered:
        return
    from pymetrix.extension import plugin_context, register as add

    from pymetrix.extension import AppPanel, ReportNote

    from .app import create_panel
    from .tried import report_note

    with plugin_context(PLUGIN):
        add("observers", SessionObserver("labbook", observe), name="labbook")
        add("panels", AppPanel("Lab book", create_panel, area="right"), name="labbook_panel")  # View → Lab book
        # reports carry "1 of 23 fitted"
        add("report_notes", ReportNote("tried", "What was tried", report_note), name="tried")
    _registered = True


__all__ = ["PLUGIN", "Chain", "ChainProblem", "Comparison", "Inventory", "ReviewBundle", "Run", "SubmissionComparison",
           "SubmissionPreview", "SubmissionVerification", "Verification", "acknowledge_handover", "brief",
           "commit_brief", "compare_runs", "compare_submissions", "current_brief", "current_environment",
           "current_plan", "declare_author", "declare_branches", "declare_environment", "declare_external_step",
           "declare_output", "export_review_bundle", "export_submission", "fingerprint", "lab_book", "lock_plan", "note",
           "objective", "observe", "open_project", "preview_submission", "register", "reveal_brief", "skip_brief",
           "specification_curve", "tried", "verify", "verify_submission"]
