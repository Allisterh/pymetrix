"""Is there a newer PyMetrix? The desktop app asks PyPI once a day when it opens, and Help → Check for updates… asks at
once (``pymetrix.ui.updates_qt``); this module is the part without Qt.

What is asked: PyPI's JSON page for ``pymetrix`` and for each installed plugin package whose name starts ``pymetrix-``
(``https://pypi.org/pypi/<name>/json``), over HTTPS, with a plain ``User-Agent: pymetrix/<version>`` and nothing else:
no query string, no identifier, nothing about the computer or the work. The package names come from what is installed,
never from PyPI's answer; a version from the answer is used only once ``packaging`` has read it as a version.

Which releases count: the newest release that has files and is not yanked; pre-releases count when the installed
version is itself a pre-release (all of PyMetrix's are alphas for now), else only final releases do.

How an update is installed (``plan``): never without the person's click, and only where it can be done safely. From
PyPI with pip, one ``python -m pip install --upgrade`` names pymetrix and each outdated plugin at its new version, with
the Python the app runs on. From a git clone (``pip install -e``), the clone's branch is pulled (``git pull
--ff-only``, as ``pymetrix-gui --latest`` does) and a package is installed again only if its ``pyproject.toml``
changed. In a conda environment, a folder this user cannot write to, or anything else not recognised, nothing is
run: the command is shown to copy. PyMetrix's setup for Windows (installer/windows) installs with pip into an
environment of its own in the account's folder, so its updates are pip's too; the setup leaves ``SETUP_MARKER`` in
that environment, so that the plan can say so. The work is done by ``pymetrix_app.update_helper`` once the app has closed.

``PYMETRIX_NO_UPDATE_CHECK=1`` switches the check on opening off (for classrooms and locked-down machines); Help →
Check for updates… still works.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ._version import __version__
from .errors import PyMetrixError

__all__ = ["CheckResult", "Installed", "Plan", "Update", "check", "due", "installed", "latest_release", "plan",
           "switched_off"]

ENV = "PYMETRIX_NO_UPDATE_CHECK"  # 1 (or true, yes, on): no check on opening
INDEX = "https://pypi.org/pypi/{name}/json"
REPOSITORY = "https://github.com/GeoffHeenan/pymetrix"
RELEASE_PAGE = REPOSITORY + "/releases/tag/v{version}"
CHANGELOG = "https://raw.githubusercontent.com/GeoffHeenan/pymetrix/v{version}/CHANGELOG.md"
ALLOWED_HOSTS = ("pypi.org", "raw.githubusercontent.com")
TIMEOUT = 6.0  # seconds for each request
DAY = 24 * 60 * 60.0
MAX_BYTES = 16 * 1024 * 1024  # a JSON page larger than this is not PyPI's
CORE = "pymetrix"
SETUP_MARKER = "pymetrix-setup.txt"  # in sys.prefix: written by PyMetrix's setup for Windows (installer/windows)
_NAME = re.compile(r"^pymetrix(?:-[a-z0-9]+)*$")  # pymetrix and pymetrix-* (canonical names): nothing else is asked about

Opener = Callable[[str, float], bytes]  # (url, timeout) -> the body; raises OSError (or ValueError) on failure


class UpdateCheckError(PyMetrixError):
    """PyPI could not be asked or its answer could not be read."""


def switched_off() -> bool:
    """Whether ``PYMETRIX_NO_UPDATE_CHECK`` switches the check on opening off."""
    return os.environ.get(ENV, "").strip().lower() not in ("", "0", "false", "no", "off")


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def user_agent() -> str:
    return f"pymetrix/{__version__}"


def fetch(url: str, timeout: float = TIMEOUT) -> bytes:
    """GET ``url`` (HTTPS, on one of ``ALLOWED_HOSTS``) and return the body. Under pytest it refuses: tests pass a
    fake opener, and an unfaked request would be a bug."""
    from urllib.parse import urlparse
    from urllib.request import Request, urlopen

    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS or parsed.query:
        raise UpdateCheckError(f"not a page the update check asks for: {url}")
    if os.environ.get("PYTEST_CURRENT_TEST"):
        raise UpdateCheckError("no network in tests: pass a fake opener")
    request = Request(url, headers={"User-Agent": user_agent(), "Accept": "application/json, text/plain"})
    with urlopen(request, timeout=timeout) as response:
        final = urlparse(response.geturl())
        if final.scheme != "https" or final.hostname not in ALLOWED_HOSTS:
            raise UpdateCheckError(f"redirected to {final.hostname or 'another site'}")
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise UpdateCheckError("the answer was too large")
    return body


# -- what is installed --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Installed:
    """An installed distribution the check asks about: its canonical name and version, whether it is an editable
    install (and from which folder), the installer that put it there, and the folder it was installed into."""

    name: str
    version: str
    editable: bool = False
    source: str = ""  # an editable install's folder
    installer: str = ""  # from the INSTALLER file: "pip", "conda", "uv"...
    location: str = ""  # site-packages (or wherever its metadata is)


def _direct_url(dist: Any) -> dict[str, Any]:
    from .plugins import _direct_url as read

    return read(dist)


def installed() -> list[Installed]:
    """pymetrix and the installed ``pymetrix-*`` distributions, the first of each name on ``sys.path``. The core's
    version is the code's own (``pymetrix.__version__``), which an editable install's metadata may not be."""
    from importlib.metadata import distributions

    from .plugins import _url_path

    found: dict[str, Installed] = {}
    for dist in distributions():
        try:
            name = _canonical(dist.metadata["Name"] or "")
        except Exception:  # noqa: BLE001, S112 - odd metadata: not ours to ask about
            continue
        if not _NAME.match(name) or name in found:
            continue
        info = _direct_url(dist)
        editable = bool((info.get("dir_info") or {}).get("editable"))
        source = _url_path(str(info.get("url", ""))) if editable and info.get("url") else ""
        try:
            installer = (dist.read_text("INSTALLER") or "").strip().lower()
        except Exception:  # noqa: BLE001
            installer = ""
        try:
            location = str(dist.locate_file(""))
        except Exception:  # noqa: BLE001
            location = ""
        version = __version__ if name == CORE else (dist.version or "")
        found[name] = Installed(name, version, editable, source, installer, location)
    if CORE not in found:  # run from a source folder without metadata
        found[CORE] = Installed(CORE, __version__)
    return [found[CORE], *(v for k, v in sorted(found.items()) if k != CORE)]


# -- what PyPI has ------------------------------------------------------------------------------------------------------

def latest_release(page: bytes | str | dict[str, Any], pre: bool) -> str | None:
    """The newest release on a PyPI JSON page that has files, none of them yanked; pre-releases only if ``pre``."""
    from packaging.version import InvalidVersion, Version

    data = json.loads(page) if isinstance(page, (bytes, str)) else page
    releases = data.get("releases") if isinstance(data, dict) else None
    if not isinstance(releases, dict):
        raise UpdateCheckError("PyPI's answer has no list of releases")
    best = None
    for text, files in releases.items():
        try:
            version = Version(str(text))
        except InvalidVersion:
            continue
        if (version.is_prerelease or version.is_devrelease) and not pre:
            continue
        if not isinstance(files, list) or not files or all(isinstance(f, dict) and f.get("yanked") for f in files):
            continue
        if best is None or version > best:
            best = version
    return str(best) if best is not None else None


def is_newer(latest: str | None, current: str) -> bool:
    from packaging.version import InvalidVersion, Version

    if not latest:
        return False
    try:
        return Version(latest) > Version(current)
    except InvalidVersion:
        return False


def _prerelease(version: str) -> bool:
    from packaging.version import InvalidVersion, Version

    try:
        parsed = Version(version)
    except InvalidVersion:
        return True  # an odd local version: let alphas count rather than miss them
    return parsed.is_prerelease or parsed.is_devrelease


@dataclass(frozen=True)
class Update:
    name: str
    installed: str
    latest: str


@dataclass
class CheckResult:
    """What a check found: the packages with a newer release, the names asked about, and an error that stopped it
    (``""`` if none). ``when`` is the time it ran (seconds since the epoch)."""

    updates: list[Update] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    error: str = ""
    when: float = 0.0
    versions: dict[str, str] = field(default_factory=dict)  # what was installed when it ran: name -> version

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> CheckResult | None:
        """A result kept from an earlier check; None if it cannot be read (a newer check is then due)."""
        try:
            data = json.loads(text)
            updates = [Update(str(u["name"]), str(u["installed"]), str(u["latest"])) for u in data.get("updates", [])]
            if any(not _NAME.match(u.name) for u in updates):
                return None
            versions = {str(k): str(v) for k, v in (data.get("versions") or {}).items()}
            return cls(updates, [str(n) for n in data.get("checked", [])], str(data.get("error", "")),
                       float(data.get("when", 0.0)), versions)
        except Exception:  # noqa: BLE001 - anything odd: check again
            return None

    def core(self) -> Update | None:
        return next((u for u in self.updates if u.name == CORE), None)


def _reason(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    text = str(reason if reason is not None else exc) or type(exc).__name__
    return text


def check(packages: list[Installed] | None = None, opener: Opener | None = None, now: float | None = None) -> CheckResult:
    """Ask PyPI for the newest release of each package (by default ``installed()``). A plugin PyPI does not know
    (one not published, or installed from a clone) is left out quietly; if pymetrix itself cannot be asked, the
    result's ``error`` says why."""
    from urllib.error import HTTPError

    opener = opener or fetch
    packages = installed() if packages is None else packages
    result = CheckResult(when=time.time() if now is None else now)
    for package in packages:
        if not _NAME.match(package.name):
            continue
        result.checked.append(package.name)
        result.versions[package.name] = package.version
        try:
            page = opener(INDEX.format(name=package.name), TIMEOUT)
            latest = latest_release(page, pre=_prerelease(package.version))
        except HTTPError as exc:
            if package.name == CORE:
                result.error = f"could not reach PyPI: HTTP {exc.code}"
                break
            continue  # a plugin not on PyPI (404) or not answering: not this check's business
        except (OSError, ValueError, UpdateCheckError) as exc:
            if package.name == CORE:
                result.error = f"could not reach PyPI: {_reason(exc)}"
                break  # offline: the plugins would fail the same way
            continue
        if is_newer(latest, package.version):
            result.updates.append(Update(package.name, package.version, str(latest)))
    return result


def due(last: float | None, now: float, interval: float = DAY) -> bool:
    """Whether a check on opening is due: never checked, a day or more since, or the clock went back."""
    return last is None or now - last >= interval or now < last


def still_valid(result: CheckResult | None, packages: list[Installed], now: float) -> bool:
    """Whether a kept result can stand for a check now: less than a day old, without an error, and made with the
    same packages at the same versions installed (after an update, or a plugin added, it cannot)."""
    if result is None or result.error or due(result.when, now):
        return False
    return result.versions == {p.name: p.version for p in packages if _NAME.match(p.name)}


def to_mention(result: CheckResult | None, dismissed: dict[str, str]) -> list[Update]:
    """The updates to tell about: those not put off with Not now at the same version."""
    if result is None:
        return []
    return [u for u in result.updates if dismissed.get(u.name) != u.latest]


def summary(updates: list[Update]) -> str:
    """One line: "pymetrix 0.1.0a30 is available (you have 0.1.0a29); also newer: pymetrix-finance 0.4.1"."""
    if not updates:
        return ""
    first, rest = updates[0], updates[1:]
    text = f"{first.name} {first.latest} is available (you have {first.installed})"
    if rest:
        text += "; also newer: " + ", ".join(f"{u.name} {u.latest}" for u in rest)
    return text


# -- what's new ---------------------------------------------------------------------------------------------------------

def changelog_section(text: str, version: str) -> str:
    """The CHANGELOG's section for ``version`` (from its "## <version>" heading to the next "## "), or ""."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(rf"^## {re.escape(version)}(?:[:\s]|$)", line)), None)
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).strip()


def whats_new(version: str, opener: Opener | None = None) -> str:
    """The release notes of pymetrix ``version``, as Markdown, from the CHANGELOG.md of its release tag on GitHub."""
    from packaging.version import Version

    version = str(Version(version))  # only a version goes into the address
    body = (opener or fetch)(CHANGELOG.format(version=version), TIMEOUT)
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
    section = changelog_section(text, version)
    if not section:
        raise UpdateCheckError(f"the CHANGELOG has no section for {version}")
    return section


# -- how to install it --------------------------------------------------------------------------------------------------

@dataclass
class Plan:
    """How to install the updates. ``kind``: "pip" (run ``steps``), "pull" (a git clone: ``git pull --ff-only`` in
    ``root``, then each of ``reinstall`` whose folder's pyproject.toml changed) or "command" (nothing is run: ``text``
    is the command to copy, ``why`` says why). ``text`` is always the command as it would be typed."""

    kind: str
    steps: list[list[str]] = field(default_factory=list)
    text: str = ""
    why: str = ""
    root: str = ""
    reinstall: list[list[str]] = field(default_factory=list)  # [pip install -e <folder>] per editable package in root


def quote(arg: str) -> str:
    """An argument as a shell (or Windows' command prompt) would need it typed."""
    return f'"{arg}"' if any(c in arg for c in " \t&()'<>|;") or not arg else arg


def shell_text(args: list[str]) -> str:
    return " ".join(quote(a) for a in args)


def _writable(folder: str) -> bool:
    return bool(folder) and os.path.isdir(folder) and os.access(folder, os.W_OK)


def _conda() -> bool:
    return (Path(sys.prefix) / "conda-meta").is_dir()


def _has_pip() -> bool:
    import importlib.util

    return importlib.util.find_spec("pip") is not None


def from_windows_setup() -> bool:
    """Whether this Python is the environment PyMetrix's setup for Windows made (``SETUP_MARKER`` in it)."""
    return (Path(sys.prefix) / SETUP_MARKER).is_file()


def _git_root(folder: str) -> str:
    """The git clone ``folder`` is in (itself or a parent with ``.git``), or ""."""
    if not folder:
        return ""
    path = Path(folder).resolve()
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return str(candidate)
    return ""


def _within(folder: str, root: str) -> bool:
    try:
        Path(folder).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def plan(updates: list[Update], packages: list[Installed] | None = None, python: str | None = None) -> Plan:
    """How to install ``updates`` here. Conservative: anything not recognised as safe to run is shown, not run."""
    python = python or sys.executable or "python"
    packages = installed() if packages is None else packages
    by_name = {p.name: p for p in packages}
    core = by_name.get(CORE, Installed(CORE, __version__))
    names = [u.name for u in updates if _NAME.match(u.name)]
    pip_args = [python, "-m", "pip", "install", "--upgrade",
                *(f"{u.name}=={u.latest}" for u in updates if u.name in names and not by_name.get(u.name, core).editable)]
    if core.editable:
        root = _git_root(core.source) or _git_root(str(Path(__file__).resolve().parent))
        if not root:
            return Plan("command", text=shell_text([python, "-m", "pip", "install", "-e", core.source or "<folder>"]),
                        why="PyMetrix is installed from a folder that is not a git clone: update the folder, then install "
                            "it again")
        pull = ["git", "-C", root, "pull", "--ff-only"]
        reinstall = [[python, "-m", "pip", "install", "-e", p.source] for p in packages
                     if p.editable and p.source and _within(p.source, root)]
        if not _writable(root):
            return Plan("command", text=shell_text(pull), why=f"this account cannot write to the clone ({root})")
        return Plan("pull", steps=[pull], text=shell_text(pull), root=root, reinstall=reinstall,
                    why="PyMetrix runs from a git clone: its branch is pulled")
    text = shell_text(pip_args)
    if len(pip_args) == 5:
        return Plan("command", text="", why="nothing installed from PyPI has a newer release")
    if getattr(sys, "frozen", False):
        return Plan("command", text=text, why="this PyMetrix is a bundled program: install the new version the way "
                                              "this one was installed")
    if _conda():
        return Plan("command", text=text, why="this is a conda environment: update it with conda, or run the command "
                                              "yourself if you installed PyMetrix there with pip")
    outdated = [by_name[n] for n in names if n in by_name and not by_name[n].editable]
    others = sorted({p.installer for p in outdated if p.installer and p.installer != "pip"})
    if others:
        return Plan("command", text=text, why=f"PyMetrix was installed with {', '.join(others)}, not pip: update it "
                                              "the same way")
    if not _has_pip():
        return Plan("command", text=text, why="pip is not available to this Python")
    folders = sorted({p.location for p in outdated if p.location})
    if any(not _writable(f) for f in folders) or not folders:
        return Plan("command", text=text, why="this account cannot write to the folder PyMetrix is installed in "
                                              f"({', '.join(folders) or 'not known'})")
    if from_windows_setup():
        return Plan("pip", steps=[pip_args], text=text,
                    why="PyMetrix was installed by its setup for Windows: pip updates the setup's own environment (a "
                        "newer setup, run over this one, does the same)")
    return Plan("pip", steps=[pip_args], text=text, why="PyMetrix was installed from PyPI with pip")
