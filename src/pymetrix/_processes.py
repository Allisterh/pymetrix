"""Long, independent pieces of work (Metropolis-Hastings chains, estimation starts) each in their own Python process.

Each job is a picklable function and its arguments. A process is started as ``python -m pymetrix._processes <file>``
with the job pickled on standard input, one linear-algebra thread, and this pymetrix on its path; the result is
pickled to the file. Not ``multiprocessing``: on Windows and macOS that imports the calling script again in each
process, which a script without ``if __name__ == "__main__":`` cannot survive (and exported pymetrix scripts have none).

``Pool`` (and ``run_in_pool``) keeps its processes for many short jobs instead: at most ``workers`` processes are
started (``python -m pymetrix._processes --pool``), each is sent what every job shares (``shared``: the data, a
model's specification) once, and then jobs one at a time, as it becomes free. Starting a Python process and importing
pymetrix takes about a second, which a fresh process per job paid for every job. Only callers whose jobs leave nothing
behind in the process use it (nowcast backtests); the others keep a fresh process per job.
"""

from __future__ import annotations

import os
import pickle
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .errors import PyMetrixError

__all__ = ["Pool", "run_in_pool", "run_in_processes"]

_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class ProcessError(PyMetrixError):
    """A job failed in its process."""


# public as pymetrix.extension.run_in_processes (provisional: may change in a minor version)
def run_in_processes(jobs: Sequence[tuple[Callable[..., Any], tuple]], workers: int,
                     done: Callable[[int, Any], Any] | None = None, what: str = "job") -> list[Any] | None:
    """The results of ``func(*args)`` for each job, ``workers`` processes at a time; ``done(i, result)`` as each ends.
    None if the jobs cannot be sent to another process (not picklable, or defined where another process cannot import
    it, such as the calling script): run them here then.

    Cancel (``pymetrix.progress``) is checked before each process is started and while waiting for them: once it is
    pressed no further process starts, and ``Cancelled`` is raised. Whatever ends the wait (Cancel, a failed job, an
    exception from ``done``), the processes still running are stopped and reaped, and their logs closed."""
    from .progress import check

    try:
        payloads = [pickle.dumps(job) for job in jobs]
    except Exception:  # noqa: BLE001 - whatever cannot be pickled
        return None
    env = _environment()
    results: list[Any] = [None] * len(jobs)
    pending = list(range(len(jobs)))
    running: dict[int, subprocess.Popen] = {}
    logs: dict[int, Any] = {}  # each process's error output, in a file: a pipe could fill and stall it
    with tempfile.TemporaryDirectory(prefix="pymetrix-", ignore_cleanup_errors=True) as folder:
        def out(j: int) -> Path:
            return Path(folder, f"{what}{j}.pkl")

        try:
            while pending or running:
                while pending and len(running) < max(1, workers):
                    check()  # cancelled: start nothing more
                    j = pending.pop(0)
                    logs[j] = open(Path(folder, f"{what}{j}.err"), "wb")  # noqa: SIM115 - closed when the process ends
                    proc = subprocess.Popen([sys.executable, "-m", "pymetrix._processes", str(out(j))], stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, stderr=logs[j], env=env)
                    running[j] = proc
                    assert proc.stdin is not None
                    try:
                        proc.stdin.write(payloads[j])
                        proc.stdin.close()
                    except OSError:  # it ended before reading its job: its log and exit status say why, below
                        pass
                check()
                for j, proc in list(running.items()):
                    if proc.poll() is None:
                        continue
                    del running[j]
                    logs[j].close()
                    error = Path(folder, f"{what}{j}.err").read_bytes().decode(errors="replace").strip()
                    if proc.returncode != 0 or not out(j).exists():
                        raise ProcessError(f"{what} {j + 1} failed in its process: {error.splitlines()[-1] if error else proc.returncode}")
                    status, value = pickle.loads(out(j).read_bytes())
                    if status == "unsendable":  # e.g. a function defined in the calling script: the caller runs the jobs
                        return None
                    if status != "ok":
                        raise ProcessError(f"{what} {j + 1}: {value}")
                    results[j] = value
                    if done is not None:
                        done(j, value)
                if running:
                    time.sleep(0.05)
        finally:  # however the wait ended: no process left running, none left unreaped, every log closed
            _stop(running)
            for log in logs.values():
                log.close()
    return results


def _environment() -> dict[str, str]:
    """A process's environment: one linear-algebra thread, and this pymetrix first on its path."""
    env = dict(os.environ)
    for name in _THREAD_VARIABLES:
        env[name] = "1"
    package_root = str(Path(__file__).resolve().parents[1])  # so each process imports this pymetrix
    env["PYTHONPATH"] = os.pathsep.join([package_root, *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]])
    return env


def _send(stream: Any, payload: bytes) -> None:
    """One message: its length (8 bytes), then the bytes."""
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _receive(stream: Any) -> bytes | None:
    """The next message on ``stream``; None once it has ended."""
    head = stream.read(8)
    if len(head) < 8:
        return None
    size = struct.unpack("<Q", head)[0]
    body = stream.read(size)
    return body if len(body) == size else None


class Unsendable(PyMetrixError):
    """What the jobs share cannot be sent to another process (not picklable): the caller runs the jobs itself."""


class Pool:
    """At most ``workers`` processes kept for many jobs, each sent ``shared`` once: ``map`` runs jobs ``(func,
    args)`` as ``func(*shared, *args)``. The processes start (and are sent ``shared``) as the pool is made, so they
    get ready while the caller does something else; ``close`` stops them. Raises ``Unsendable`` if ``shared`` cannot
    be pickled. Cancel (``pymetrix.progress``) is checked before each process starts and while ``map`` waits."""

    def __init__(self, workers: int, shared: tuple = (), what: str = "job"):
        from .progress import check

        try:
            self.common = pickle.dumps(tuple(shared))
        except Exception as exc:  # noqa: BLE001 - whatever cannot be pickled
            raise Unsendable(str(exc)) from None
        self.what = what
        self.todo: queue.SimpleQueue[int | None] = queue.SimpleQueue()
        self.answers: queue.SimpleQueue[tuple[int, int, str, Any]] = queue.SimpleQueue()
        self.payloads: list[bytes] = []
        self.running: dict[int, subprocess.Popen] = {}
        self.procs: list[subprocess.Popen] = []
        self.logs: dict[int, Any] = {}  # each process's error output, in a file: a pipe could fill and stall it
        self.threads: list[threading.Thread] = []
        self.folder = tempfile.TemporaryDirectory(prefix="pymetrix-", ignore_cleanup_errors=True)
        self.idle = False  # every job answered: the processes wait for more, and end once their input is closed
        env = _environment()
        try:
            for k in range(max(1, workers)):
                check()  # cancelled: start nothing more
                self.logs[k] = open(Path(self.folder.name, f"{what}{k}.err"), "wb")  # noqa: SIM115 - closed in close()
                proc = subprocess.Popen([sys.executable, "-m", "pymetrix._processes", "--pool"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.logs[k], env=env)
                self.running[k] = proc
                self.procs.append(proc)
                self.threads.append(threading.Thread(target=self._converse, args=(k, proc), name=f"pymetrix {what} {k}",
                                                     daemon=True))
                self.threads[-1].start()
        except BaseException:
            self.close()
            raise

    def _converse(self, k: int, proc: subprocess.Popen) -> None:
        """Process ``k``'s side, on its own thread: what is shared, then a job at a time until told to stop (None);
        each answer to ``answers`` as (process, job, status, value)."""
        j = -1
        try:
            assert proc.stdin is not None and proc.stdout is not None
            _send(proc.stdin, self.common)
            while (got := self.todo.get()) is not None:
                j = got
                _send(proc.stdin, self.payloads[j])
                answer = _receive(proc.stdout)
                if answer is None:
                    self.answers.put((k, j, "ended", None))
                    return
                status, value = pickle.loads(answer)
                self.answers.put((k, j, status, value))
                if status != "ok":
                    return
        except Exception as exc:  # noqa: BLE001 - a broken pipe: the process ended (its log says why), or was stopped
            self.answers.put((k, j, "ended", f"{type(exc).__name__}: {exc}"))

    def map(self, jobs: Sequence[tuple[Callable[..., Any], tuple]], done: Callable[[int, Any], Any] | None = None) -> list[Any] | None:
        """The results of the jobs (the next job goes to whichever process is free first); ``done(i, result)`` as
        each ends. None if a job or ``shared`` cannot be sent to another process (a function defined in the calling
        script): run them here then. Once per pool."""
        from .progress import check

        try:
            self.payloads = [pickle.dumps(job) for job in jobs]
        except Exception:  # noqa: BLE001 - whatever cannot be pickled
            return None
        for j in range(len(jobs)):
            self.todo.put(j)
        for _ in self.running:
            self.todo.put(None)
        results: list[Any] = [None] * len(jobs)
        left = len(jobs)
        while left:
            check()
            try:
                k, j, status, value = self.answers.get(timeout=0.05)
            except queue.Empty:
                continue
            if status == "unsendable":  # e.g. a function defined in the calling script: the caller runs the jobs
                return None
            if status == "ended":
                try:
                    self.running[k].wait(timeout=30)
                except subprocess.TimeoutExpired:  # pragma: no cover - its output closed: it is ending
                    pass
                self.logs[k].close()
                error = Path(self.folder.name, f"{self.what}{k}.err").read_bytes().decode(errors="replace").strip()
                reason = error.splitlines()[-1] if error else value or self.running[k].returncode
                raise ProcessError(f"{self.what} {j + 1} failed in its process: {reason}" if j >= 0 else
                                   f"a {self.what} process failed: {reason}")
            if status != "ok":
                raise ProcessError(f"{self.what} {j + 1}: {value}")
            results[j] = value
            left -= 1
            if done is not None:
                done(j, value)
        self.idle = True
        return results

    def close(self) -> None:
        """Stop the processes (idle ones end on their own once their input is closed; one in the middle of a job is
        stopped) and reap them, and close every pipe and log."""
        for _ in self.running:  # threads still waiting for a job (Cancel before map): told to stop
            self.todo.put(None)
        for proc in self.procs:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
        if self.idle:
            for proc in self.procs:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:  # pragma: no cover - stopped below
                    pass
        _stop(self.running)
        for thread in self.threads:
            thread.join(timeout=5)
        for proc in self.procs:
            if proc.stdout is not None:
                proc.stdout.close()
        for log in self.logs.values():
            log.close()
        self.folder.cleanup()

    def __enter__(self) -> Pool:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def run_in_pool(jobs: Sequence[tuple[Callable[..., Any], tuple]], workers: int, done: Callable[[int, Any], Any] | None = None,
                what: str = "job", shared: tuple = ()) -> list[Any] | None:
    """The results of ``func(*shared, *args)`` for each job ``(func, args)``, in at most ``workers`` processes kept for
    all the jobs (``Pool``); ``done(i, result)`` as each ends. None if the jobs or ``shared`` cannot be sent to another
    process: run them here then. As ``run_in_processes``: Cancel is checked before each process starts and while
    waiting, and raises ``Cancelled``; whatever ends the wait, the processes are stopped and reaped."""
    if not jobs:
        return []
    try:
        pool = Pool(min(max(1, workers), len(jobs)), shared, what)
    except Unsendable:
        return None
    with pool:
        return pool.map(jobs, done)


def _stop(running: dict[int, subprocess.Popen]) -> None:
    """Stop the processes still running and wait for each to end (so none is left a zombie)."""
    for proc in running.values():
        if proc.poll() is None:
            proc.kill()
    for proc in running.values():
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:  # pragma: no cover - killed processes end at once
            pass
    running.clear()


def pool() -> None:
    """A process kept for many jobs (``run_in_pool``): what the jobs share, then jobs until its input ends; each
    answer on standard output. What a job prints goes nowhere, as in ``run_in_processes``."""
    channel = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)
    source = sys.stdin.buffer
    first = _receive(source)
    if first is None:
        return
    try:
        shared = pickle.loads(first)
    except Exception as exc:  # noqa: BLE001 - defined where this process cannot import it
        _send(channel, pickle.dumps(("unsendable", f"{type(exc).__name__}: {exc}")))
        return
    while (message := _receive(source)) is not None:
        try:
            func, args = pickle.loads(message)
        except Exception as exc:  # noqa: BLE001 - defined where this process cannot import it
            _send(channel, pickle.dumps(("unsendable", f"{type(exc).__name__}: {exc}")))
            return
        result = _run(func, (*shared, *args))
        try:
            answer = pickle.dumps(result)
        except Exception as exc:  # noqa: BLE001 - a result that cannot be sent back
            answer = pickle.dumps(("error", f"its result cannot be sent back: {type(exc).__name__}: {exc}"))
        _send(channel, answer)


def main() -> None:
    if sys.argv[1:] == ["--pool"]:
        pool()
        return
    try:
        func, args = pickle.loads(sys.stdin.buffer.read())
    except Exception as exc:  # noqa: BLE001 - defined where this process cannot import it
        result: tuple[str, Any] = ("unsendable", f"{type(exc).__name__}: {exc}")
    else:
        result = _run(func, args)
    with open(sys.argv[1], "wb") as f:
        pickle.dump(result, f)


def _run(func: Callable[..., Any], args: tuple) -> tuple[str, Any]:
    try:
        return ("ok", func(*args))
    except Exception as exc:  # noqa: BLE001 - reported by the calling process
        return ("error", f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
