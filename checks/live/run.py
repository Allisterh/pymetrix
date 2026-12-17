"""Run the live provider checks, or summarise their results (.github/workflows/live-providers.yml).

    python checks/live/run.py list                                   # the groups, one per line
    python checks/live/run.py run ecb --results out/ecb.json --responses out/responses
    python checks/live/run.py summary out/*.json                     # the table, also to $GITHUB_STEP_SUMMARY

``run`` asks the providers (the network): it is for the scheduled workflow, or a person checking by hand. It exits 1
when a check failed (skipped checks do not fail it). pymetrix's caches are off and its home is a temporary folder, so
every check asks the provider afresh and nothing is left behind.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import livecheck  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the groups, one per line")
    run = sub.add_parser("run", help="run a group's checks (asks the providers)")
    run.add_argument("group")
    run.add_argument("--results", help="write the results here (JSON)")
    run.add_argument("--responses", help="write each failed check's responses (their first KB) to this folder")
    summary = sub.add_parser("summary", help="the table of results files, to $GITHUB_STEP_SUMMARY when set")
    summary.add_argument("files", nargs="*")
    summary.add_argument("--fail", action="store_true", help="exit 1 when a check failed")
    summary.add_argument("--all-groups", action="store_true", help="a group with no results file is shown as failed")
    args = parser.parse_args(argv)

    if args.command == "summary":
        results = livecheck.read_results(sorted(args.files))
        if args.all_groups:
            from providers import CHECKS  # noqa: PLC0415  (pymetrix is not imported: the checks import it when they run)

            results += livecheck.missing_groups(results, livecheck.groups(CHECKS))
        print(livecheck.write_summary(results))
        return 1 if args.fail and livecheck.failed(results) else 0

    from providers import CHECKS  # noqa: PLC0415  (imports pymetrix only when needed)

    if args.command == "list":
        print("\n".join(livecheck.groups(CHECKS)))
        return 0

    with tempfile.TemporaryDirectory(prefix="pymetrix-live-") as home, livecheck.offline_cache(home):
        recorder = livecheck.Recorder()
        with recorder.patched():
            results = livecheck.run_group(CHECKS, args.group, recorder=recorder)
    for r in results:
        print(f"{r.status:8} {r.provider}: {r.check} ({r.seconds:.1f}s) {r.message}")
    if args.results:
        livecheck.write_results(results, args.results)
    if args.responses:
        livecheck.write_responses(results, args.responses)
    livecheck.write_summary(results, title=f"Live provider checks: {args.group}")
    return 1 if livecheck.failed(results) else 0


if __name__ == "__main__":
    sys.exit(main())
