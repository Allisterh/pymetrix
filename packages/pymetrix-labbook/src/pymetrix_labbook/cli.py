"""``pymetrix-labbook``: check a project's lab book, list its entries, or serve read-only audit tools over MCP.

``pymetrix-labbook verify`` exits 0 when the checks found no error, 1 when they did, and with ``--strict`` 2 when there
is no error but the numerical replay was not complete (not run, blocked by an unavailable source, or partial), or a
supplied or approved source file differs from the one imported or is unavailable.

``pymetrix-labbook submission`` writes a deposit's inventory (``SUBMISSION.json``) and runs the workfile's exports into
the deposit; ``declare`` adds a file made outside pymetrix; ``verify-submission`` checks the deposit. It exits 0 when
the workfile verifies and every publication file and its numbers match, 1 when something does not (the headline names
it), and with ``--strict`` 2 when nothing failed but something was not checked (the replay, or some numbers).
``compare-submissions A B`` compares two deposits (folders, inventories or zip archives) criterion by criterion; it
exits 0, and with ``--strict`` 1 when a shared fit's sample, terms, coefficients or standard errors differ beyond the
tolerance (``--tolerance``, absolute, default 1e-8).

``pymetrix-labbook handover`` opens a project, records an acknowledged handover (and, with ``--author``, the declared
author), and saves it in place. ``declare-environment`` (an environment run outside PyMetrix, for a stage of the work:
``declare_environment``), ``declare-branches`` (the workfiles that are branches of this one: ``declare_branches``)
and ``declare-external-step`` (a preparation step run outside PyMetrix, with its inputs' and outputs' SHA-256:
``declare_external_step``) do the same with their declarations. These four are the commands here that write the
project; each saves only to the file as it opened it (a project saved meanwhile by another session is refused, and
left as it is). Opening a project and not saving it records nothing, so a declaration is in the file only when saved.
``sessions`` lists each session with its account label, declared author and environment.

``submission --dry-run`` lists what ``submission`` would write (each file, its size, the citations and terms it
carries) and the warnings, and writes nothing. ``review-bundle`` writes one zip a referee can check offline: the
workfile, its lab book, the deposit's inventory and files when there is one, and ``REVIEW.md`` and ``REVIEW.html``
(``export_review_bundle``). It exits 0 when the workfile verifies and 1 when it does not; the bundle is written
either way."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pymetrix-labbook", description="Check or list the lab book of a pymetrix project.")
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("verify", help="check the chain, the save log, the steps and a replay")
    check.add_argument("project")
    check.add_argument("--no-replay", action="store_true", help="check the lab book only, without opening the project")
    check.add_argument("--trust", action="store_true", help="run the project's typed code in the replay and read the files "
                       "it reads outside itself, comparing each source file with the one imported (read it first)")
    check.add_argument("--source", action="append", default=[], metavar="FILE",
                       help="a delivered source file to compare with the one imported (matched by file name, or "
                            "NAME=FILE for dataset NAME); repeat for several")
    check.add_argument("--strict", action="store_true",
                       help="exit 2 unless the numerical replay is complete: for editorial automation")
    export = sub.add_parser("submission", help="write a deposit's inventory (SUBMISSION.json) for a workfile, and run "
                            "its exports into the deposit")
    export.add_argument("project")
    export.add_argument("--folder", help="the deposit folder (default: the workfile's)")
    export.add_argument("--stage", default="", help="the submission's stage, for messages: e.g. revised")
    export.add_argument("--no-exports", action="store_true", help="do not run the workfile's exports")
    export.add_argument("--trust", action="store_true", help="run the project's typed code when running the exports")
    export.add_argument("--force", action="store_true", help="replace an existing inventory")
    export.add_argument("--dry-run", action="store_true", help="list what would be written, and the warnings; write "
                        "nothing")
    declare = sub.add_parser("declare", help="add a file made outside pymetrix (a table, figure or point index) to a "
                             "deposit's inventory")
    declare.add_argument("inventory", help="SUBMISSION.json, or the deposit folder")
    declare.add_argument("file", help="the file, inside the deposit folder")
    declare.add_argument("--kind", default="", choices=["", "table", "figure", "points", "report", "file"],
                         help="default: from the extension")
    declare.add_argument("--label", default="", help='as the paper calls it, e.g. "Figure 1" (default: numbered by kind)')
    declare.add_argument("--points", help="a figure's point index: a CSV with a row per point and its source fit")
    declare.add_argument("--result", action="append", default=[], metavar="NAME",
                         help="a result the file comes from (repeat); those its numbers name are added")
    declare.add_argument("--term", default="", help="the coefficient every row reports, when the CSV has no term column")
    declare.add_argument("--column", action="append", default=[], metavar="COLUMN=QUANTITY",
                         help="read COLUMN as QUANTITY (coef, se, t, p, ci_low, ci_high, nobs, r2, r2_adj, aic, bic, "
                              "loglike...); repeat. Default: by the column's name")
    declare.add_argument("--result-column", default="", help="the column naming each row's result (default: model, result...)")
    declare.add_argument("--entry-column", default="", help="the column with each row's lab-book entry (default: labbook_entry...)")
    declare.add_argument("--term-column", default="", help="the column naming each row's term (default: term...)")
    vsub = sub.add_parser("verify-submission", help="check a deposit: the workfile, the numbers behind each output, "
                          "and each publication file against the inventory")
    vsub.add_argument("target", help="SUBMISSION.json, or the deposit folder")
    vsub.add_argument("--project", help="the workfile (default: the one the inventory names)")
    vsub.add_argument("--no-replay", action="store_true", help="compare the numbers with the lab book's record only")
    vsub.add_argument("--trust", action="store_true", help="as for verify")
    vsub.add_argument("--no-rerun", action="store_true", help="do not run a pymetrix export again when its bytes differ")
    vsub.add_argument("--strict", action="store_true", help="exit 2 unless everything was checked: for editorial automation")
    csub = sub.add_parser("compare-submissions", help="compare two deposits: the fits and citations in only one, the "
                          "shared fits' samples and numbers, the publication files' bytes, the environments (context) "
                          "and each workfile's replay")
    csub.add_argument("a", help="the first deposit: its folder, SUBMISSION.json or a zip archive of it")
    csub.add_argument("b", help="the second deposit (the revised one), as for A")
    csub.add_argument("--tolerance", type=float, default=1e-8, help="absolute numerical tolerance (default 1e-8)")
    csub.add_argument("--no-replay", action="store_true", help="compare the lab books' records, without replaying "
                      "the workfiles")
    csub.add_argument("--trust", action="store_true", help="as for verify, for both replays")
    csub.add_argument("--strict", action="store_true", help="exit 1 when a shared fit's sample, terms, coefficients or "
                      "standard errors differ beyond the tolerance")
    show = sub.add_parser("show", help="list the lab book's entries")
    show.add_argument("project")
    listing = sub.add_parser("sessions", help="list the lab book's sessions: who, declared author, environment")
    listing.add_argument("project")
    hand = sub.add_parser("handover", help="record that you took over the work, and save the project in place")
    hand.add_argument("project")
    hand.add_argument("--note", default="", help="what the handover covers")
    hand.add_argument("--author", default="", help="your name, recorded as declared (self-reported) beside the "
                      "account label")
    hand.add_argument("--trust", action="store_true", help="run the project's typed code when opening it")
    env = sub.add_parser("declare-environment", help="record an environment run outside PyMetrix (e.g. the data's "
                         "preparation), and save the project in place")
    env.add_argument("project")
    env.add_argument("--stage", default="preparation", help="the stage of the work it ran (default: preparation)")
    env.add_argument("--lock", help="its lock file (requirements.txt, uv.lock ...), recorded by name and SHA-256 with "
                     "its name==version lines")
    env.add_argument("--python", default="", help="its Python version, as declared")
    env.add_argument("--platform", default="", help="its platform, as declared")
    env.add_argument("--package", action="append", default=[], metavar="NAME==VERSION",
                     help="a package and its version, as declared; repeat for several")
    branches = sub.add_parser("declare-branches", help="name the workfiles that are branches of this one, and save the "
                              "project in place")
    branches.add_argument("project")
    branches.add_argument("files", nargs="+", metavar="FILE",
                          help="a branch's workfile (relative to the project's folder; an absolute path keeps its name only)")
    step = sub.add_parser("declare-external-step", help="record a preparation step run outside PyMetrix (a Stata "
                          "do-file, an R script, an edit by hand), with its files' SHA-256, and save the project in place")
    step.add_argument("project")
    step.add_argument("name", help='what the step did, e.g. "clean the survey"')
    step.add_argument("--command", default="", help='how it was run, as declared, e.g. "stata -b do prepare.do"')
    step.add_argument("--input", action="append", default=[], metavar="FILE",
                      help="a file it read (recorded by name and SHA-256); repeat for several")
    step.add_argument("--output", action="append", default=[], metavar="FILE",
                      help="a file it wrote (recorded by name and SHA-256; verify checks it where present); repeat")
    bundle = sub.add_parser("review-bundle", help="write one zip a referee can check offline: the workfile, its lab "
                            "book, the deposit's inventory and files, and REVIEW.md and REVIEW.html")
    bundle.add_argument("project")
    bundle.add_argument("-o", "--output", default="", help="the zip to write, or a folder for <workfile>-review.zip "
                        "(default: beside the workfile)")
    bundle.add_argument("--deposit", default="", help="the deposit's folder or SUBMISSION.json (default: the workfile's "
                        "folder, when its inventory names this workfile)")
    bundle.add_argument("--no-replay", action="store_true", help="summarise the lab book's record, without replaying")
    bundle.add_argument("--trust", action="store_true", help="as for verify")
    for declaring in (env, branches, step):
        declaring.add_argument("--note", default="", help="what the declaration covers")
        declaring.add_argument("--author", default="", help="your name, recorded as declared (self-reported) beside the "
                               "account label")
        declaring.add_argument("--trust", action="store_true", help="run the project's typed code when opening it")
    audit = sub.add_parser("audit", help="serve read-only audit tools over MCP (stdio), for an auditor's assistant")
    audit.add_argument("project")
    args = parser.parse_args(argv)
    from pymetrix.errors import ProjectChangedOnDisk, SpecificationError

    try:
        return _run(args)
    except ProjectChangedOnDisk as exc:  # a save over a project file another session saved since, refused
        print(f"pymetrix-labbook {args.action}: {exc}", file=sys.stderr)
        return 1
    except SpecificationError as exc:  # a project file refused (damaged, hostile, not a project): say why, no traceback
        where = next((getattr(args, k) for k in ("project", "target", "inventory") if getattr(args, k, None)),
                     f"pymetrix-labbook {args.action}")
        print(f"{where}: {exc}", file=sys.stderr)
        return 1
    except (FileExistsError, ValueError) as exc:  # an inventory refused, or a file not in the deposit
        print(f"pymetrix-labbook {args.action}: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.action == "audit":
        from .audit import build_audit_server

        build_audit_server(args.project).run("stdio")
        return 0

    if args.action == "verify":
        from .verify import verify

        sources: dict[str, str] = {}  # dataset name -> file; files given alone are matched by file name
        for i, given in enumerate(args.source):
            name, eq, file = given.partition("=")
            if eq and not Path(given).exists():
                sources[name] = file
            else:
                sources[f"file {i + 1}"] = given
        result = verify(args.project, replay=not args.no_replay, trust=True if args.trust else None, sources=sources)
        print(result)
        if not result.ok:
            return 1
        if args.strict and not result.complete:
            print("\nStrict: not complete: " + "; ".join(result.strict_problems))
            return 2
        return 0

    if args.action == "sessions":
        from .environment import environment_report
        from .audit import read_lab_book

        status, changes, lines = environment_report(read_lab_book(args.project))
        print(status + (": " + "; ".join(changes) if changes else ""))
        for line in lines:
            print(line)
        print("(an opened entry is kept only when the project is saved: opening without saving leaves no trace)")
        return 0

    if args.action == "handover":
        from pymetrix.commands import save_project

        from .environment import acknowledge_handover, open_project

        session = open_project(args.project, author=args.author or None, trust=True if args.trust else None)
        entry = acknowledge_handover(session, args.note)
        save_project(session, args.project)
        acknowledged = entry["data"].get("acknowledges", {})
        print(f"Handover recorded at entry {entry['seq']}"
              + (f", acknowledging the save at entry {acknowledged['entry']}" if acknowledged else "")
              + f"; saved {args.project}")
        return 0

    if args.action == "review-bundle":
        from .bundle import export_review_bundle

        made = export_review_bundle(args.project, args.output or None, deposit=args.deposit or None,
                                    replay=not args.no_replay, trust=True if args.trust else None)
        print(f"Wrote {made.path}: {len(made.files)} file(s), {made.headline}")
        for name, size, digest in made.files:
            print(f"  - {name} ({size} bytes, SHA-256 {digest[:16]})")
        for warning in made.warnings:
            print(f"  ! {warning}")
        return 0 if made.ok else 1

    if args.action in ("declare-environment", "declare-branches", "declare-external-step"):
        from pymetrix.commands import save_project

        from .environment import declare_branches, declare_environment, declare_external_step, open_project

        packages = {}
        for given in getattr(args, "package", []):
            name, eq, version = given.partition("==")
            if not (eq and name.strip() and version.strip()):
                raise ValueError(f"--package {given}: give NAME==VERSION")
            packages[name.strip()] = version.strip()
        session = open_project(args.project, author=args.author or None, trust=True if args.trust else None)
        if args.action == "declare-environment":
            entry = declare_environment(session, args.stage, lock=args.lock, python=args.python, platform=args.platform,
                                        packages=packages or None, note=args.note)
            data = entry["data"]
            what = (f"{data['stage']} environment declared"
                    + (f", lock file {data['lock']['file']} ({data['lock'].get('distributions', 0)} pinned)" if "lock" in data else "")
                    + (f", {len(data['packages'])} package(s)" if "packages" in data else ""))
        elif args.action == "declare-external-step":
            entry = declare_external_step(session, args.name, args.command or None, inputs=args.input,
                                          outputs=args.output, note=args.note)
            data = entry["data"]
            what = (f"external step {data['name']} declared, {len(data['inputs'])} input(s) and "
                    f"{len(data['outputs'])} output(s) with their SHA-256")
        else:
            entry = declare_branches(session, args.files, note=args.note)
            what = "branches declared: " + ", ".join(entry["data"]["files"])
        save_project(session, args.project)
        print(f"{what[0].upper()}{what[1:]} at entry {entry['seq']}; saved {args.project}")
        return 0

    if args.action == "submission":
        from .submission import export_submission, preview_submission

        if args.dry_run:
            print(preview_submission(args.project, args.folder, stage=args.stage, exports=not args.no_exports,
                                     trust=True if args.trust else None, overwrite=args.force))
            return 0
        inventory = export_submission(args.project, args.folder, stage=args.stage, exports=not args.no_exports,
                                      trust=True if args.trust else None, overwrite=args.force)
        print(f"Wrote {inventory.path}: workfile {inventory.data['workfile']['path']} (Lab Book head "
              f"{inventory.data['workfile']['labbook_head'][:16]}), {len(inventory.outputs)} export(s)")
        for output in inventory.outputs:
            print(f"  - {output['label']}: {output['path']} ({len(output['values'])} number(s))")
        for note in inventory.data.get("notes", []):
            print(f"  ! {note}")
        return 0

    if args.action == "declare":
        from .submission import declare_output

        columns = {}
        for given in args.column:
            col, eq, quantity = given.rpartition("=")
            if not eq:
                raise ValueError(f"--column {given}: give COLUMN=QUANTITY")
            columns[col] = quantity
        output = declare_output(args.inventory, args.file, args.kind, label=args.label, results=args.result,
                                points=args.points, term=args.term, columns=columns or None,
                                result_column=args.result_column, entry_column=args.entry_column,
                                term_column=args.term_column)
        print(f"Declared {output['label']}: {output['path']} ({output['kind']}, SHA-256 {output['sha256'][:16]}, "
              f"{len(output['values'])} number(s) from {len(output['results'])} result(s))")
        return 0

    if args.action == "verify-submission":
        from .submission import verify_submission

        checked = verify_submission(args.target, args.project, replay=not args.no_replay,
                                    trust=True if args.trust else None, rerun=not args.no_rerun)
        print(checked)
        if not checked.ok:
            return 1
        if args.strict and not checked.complete:
            print("\nStrict: not complete: " + "; ".join(checked.strict_problems))
            return 2
        return 0

    if args.action == "compare-submissions":
        from .submission_compare import compare_submissions

        compared = compare_submissions(args.a, args.b, args.tolerance, replay=not args.no_replay,
                                       trust=True if args.trust else None)
        print(compared)
        if args.strict and compared.numerical_differences:
            print("\nStrict: numerical differences beyond the tolerance")
            return 1
        return 0

    from ._archive import open_project
    from .chain import Chain
    from .recorder import FILE, KEY
    from .verify import describe_actor

    with open_project(args.project) as z:
        try:
            blob = z.read(f"attachments/{KEY}/{FILE}")
        except KeyError:
            print(f"{args.project} has no lab book", file=sys.stderr)
            return 1
    for e in Chain.from_bytes(blob).entries:
        data = e.get("data", {})
        what = (data.get("code") or ", ".join(data.get("codes", [])) or data.get("path", "") or data.get("title", "")
                or (f"declared author {data['declared']}" if isinstance(data.get("declared"), str) else "")
                or (f"{data.get('stage', '')} environment, declared" if e.get("event") == "environment" else "")
                or (", ".join(data["files"]) if e.get("event") == "branches" else "")
                or (f"external step {data.get('name', '')}, declared" if e.get("event") == "external_step" else "")
                or data.get("note", "")
                or data.get("text", "") or data.get("reason", "")
                or (f"{len(data['specifications'])} specification(s)" if "specifications" in data else "")
                or data.get("brief", {}).get("title", "") or data.get("hash", ""))
        first = str(what).strip().splitlines()[0] if str(what).strip() else ""
        by = describe_actor(e.get("by")) if "by" in e else ""
        print(f"{e.get('seq', '?'):>4}  {e.get('time', '')}  {e.get('event', '?'):<9} {e.get('during', ''):<13} {by:<24} {first}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
