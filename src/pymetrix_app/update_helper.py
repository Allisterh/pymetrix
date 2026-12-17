"""Install a PyMetrix update once the app has closed, then start the app again: ``python -m pymetrix_app.update_helper
<plan.json>``, started by Help → Check for updates… or the update bar's **Install and restart**
(``pymetrix.ui.updates_qt``).

The app cannot replace its own files while it runs (on Windows, files in use cannot be replaced at all), so it writes
a plan, starts this helper with a pipe on its standard input, and closes. The helper waits for that pipe to close
(the app's process has ended, however it ended), runs the plan's commands showing their output, writes a report, and
starts the app again with ``--update-report <report>`` (and the project that was open), which says how it went. If a
command fails, the app starts as it was and the report holds the error and the command to copy.

This module uses only the standard library and imports nothing of pymetrix: while pip replaces pymetrix and its
dependencies, nothing of theirs is loaded here.

The plan (JSON): ``kind`` ("pip" or "pull"), ``steps`` (commands, each a list of arguments), ``text`` (the command as
typed), ``root`` and ``reinstall`` (for "pull": the clone, and ``pip install -e`` commands run only if the folder's
pyproject.toml changed), ``restart`` (the command that starts the app) and ``report`` (where to write the report).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

WAIT_SECONDS = 600.0  # for the app to close (saving a large project, stopping Java)
TAIL = 6000  # characters of output kept in the report

Runner = Callable[[list[str], Callable[[str], None]], int]  # (command, show a line) -> exit code


def wait_for_app(stream: IO[Any] | None, timeout: float = WAIT_SECONDS) -> bool:
    """Wait until ``stream`` (the pipe from the app) reaches its end: the app's process has ended. False if it is
    still open after ``timeout`` seconds."""
    if stream is None:
        return True
    done = threading.Event()

    def drain() -> None:
        try:
            while stream.read(4096):
                pass
        except (OSError, ValueError):
            pass
        done.set()

    threading.Thread(target=drain, daemon=True).start()
    return done.wait(timeout)


def run(command: list[str], show: Callable[[str], None]) -> int:
    """Run ``command``, showing each line of its output as it comes; its exit code (127 if it could not start)."""
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   text=True, encoding="utf-8", errors="replace")
    except OSError as exc:
        show(f"could not start {command[0]}: {exc}")
        return 127
    assert process.stdout is not None
    for line in process.stdout:
        show(line.rstrip("\n"))
    return process.wait()


def start(command: list[str]) -> None:
    """Start the app again, on its own (it outlives this helper)."""
    flags: dict[str, Any] = {}
    if sys.platform == "win32":
        flags["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        flags["start_new_session"] = True
    subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     close_fds=True, **flags)


def _capture(command: list[str], runner: Runner) -> tuple[int, str]:
    lines: list[str] = []
    code = runner(command, lines.append)
    return code, "\n".join(lines).strip()


def apply(plan: dict[str, Any], runner: Runner, show: Callable[[str], None]) -> dict[str, Any]:
    """Run the plan's commands; the report: ``ok``, ``summary``, ``command`` (to copy if it failed) and ``output``."""
    log: list[str] = []

    def say(line: str) -> None:
        log.append(line)
        show(line)

    def step(command: list[str]) -> int:
        say("> " + " ".join(command))
        return runner(command, say)

    kind = plan.get("kind")
    text = str(plan.get("text", ""))
    ok, summary = True, ""
    if kind == "pull":
        root = str(plan["root"])
        code, before = _capture(["git", "-C", root, "rev-parse", "HEAD"], runner)
        for command in plan.get("steps", []):
            if step(list(command)) != 0:
                ok, summary = False, "git pull did not complete"
                break
        if ok:
            code, after = _capture(["git", "-C", root, "rev-parse", "HEAD"], runner)
            if code == 0 and before and after and before != after:
                code, changed = _capture(["git", "-C", root, "diff", "--name-only", before, after], runner)
                changed_files = {line.strip().replace("\\", "/") for line in changed.splitlines()}
                for command in plan.get("reinstall", []):
                    folder = Path(command[-1])
                    try:
                        rel = folder.resolve().relative_to(Path(root).resolve()).as_posix()
                    except ValueError:
                        continue
                    manifest = "pyproject.toml" if rel in ("", ".") else f"{rel}/pyproject.toml"
                    if manifest in changed_files and step(list(command)) != 0:
                        ok, summary = False, f"pip install -e {folder} did not complete"
                        text = " ".join(command)
                        break
                if ok:
                    summary = f"updated {before[:9]} → {after[:9]}"
            elif ok:
                summary = "already up to date"
    else:
        for command in plan.get("steps", []):
            if step(list(command)) != 0:
                ok, summary = False, "pip did not complete"
                break
        if ok:
            summary = "installed"
    return {"ok": ok, "summary": summary, "command": text, "output": "\n".join(log)[-TAIL:]}


def main(argv: list[str] | None = None, stdin: IO[Any] | None = None, runner: Runner = run,
         starter: Callable[[list[str]], None] = start, out: Callable[[str], None] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: python -m pymetrix_app.update_helper <plan.json>", file=sys.stderr)
        return 2
    plan = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    show = out or (lambda line: print(line, flush=True))
    show("PyMetrix update: waiting for PyMetrix to close…")
    if not wait_for_app(sys.stdin.buffer if stdin is None and sys.stdin is not None else stdin,
                        float(plan.get("wait", WAIT_SECONDS))):
        report = {"ok": False, "summary": "PyMetrix did not close, so nothing was installed",
                  "command": plan.get("text", ""), "output": ""}
    else:
        report = apply(plan, runner, show)
    show("Done: " + report["summary"] if report["ok"] else "Not done: " + report["summary"])
    where = Path(plan["report"])
    try:
        where.write_text(json.dumps(report), encoding="utf-8")
    except OSError as exc:
        show(f"could not write the report: {exc}")
    restart = [*plan["restart"], "--update-report", str(where)]
    show("Starting PyMetrix again…")
    try:
        starter(restart)
    except OSError as exc:
        show(f"could not start PyMetrix again ({exc}); start it as usual")
        return 1
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
