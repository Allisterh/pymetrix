"""A newer PyMetrix (pymetrix.updates, and the update helper pymetrix_app.update_helper), without Qt and without the
network: PyPI's answers, pip, git and the clock are all faked. The app's side (the bar, Help → Check for updates…,
Preferences) is in tests/test_ui_updates.py."""

import io
import json
import os
from urllib.error import HTTPError, URLError

import pytest

from pymetrix import updates
from pymetrix.updates import CheckResult, Installed, Update


def _page(*versions, yanked=(), empty=()):
    """A PyPI JSON page with these releases (each with a file, unless ``empty``; ``yanked`` ones yanked)."""
    return json.dumps({"info": {"version": "ignored"},
                       "releases": {v: ([] if v in empty else [{"filename": f"x-{v}.whl", "yanked": v in yanked}])
                                    for v in versions}}).encode()


class FakePyPI:
    """Answers by package name; records what was asked. A value that is an exception is raised."""

    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def __call__(self, url, timeout):
        assert url.startswith("https://pypi.org/pypi/") and url.endswith("/json") and "?" not in url
        assert 0 < timeout <= 10
        name = url.split("/")[-2]
        self.asked.append(name)
        answer = self.pages.get(name, HTTPError(url, 404, "Not Found", {}, None))
        if isinstance(answer, BaseException):
            raise answer
        return answer


CORE = Installed("pymetrix", "0.1.0a29", installer="pip", location="")
FINANCE = Installed("pymetrix-finance", "0.1.0a29", installer="pip", location="")


def test_the_newest_release_counts_pre_releases_only_for_a_pre_release():
    page = _page("0.1.0a28", "0.1.0a29", "0.1.0a30", "0.0.9")
    assert updates.latest_release(page, pre=True) == "0.1.0a30"
    assert updates.latest_release(page, pre=False) == "0.0.9"  # a final release: alphas do not count
    assert updates.latest_release(_page("0.1.0a29", "0.1.0a31", yanked={"0.1.0a31"}), pre=True) == "0.1.0a29"
    assert updates.latest_release(_page("0.1.0a29", "0.1.0a31", empty={"0.1.0a31"}), pre=True) == "0.1.0a29"
    assert updates.latest_release(_page("not-a-version", "0.1.0b1"), pre=True) == "0.1.0b1"
    assert updates.latest_release(_page("0.1.0rc1", "0.1.0"), pre=True) == "0.1.0"
    assert updates.is_newer("0.1.0a30", "0.1.0a29") and updates.is_newer("0.1.0", "0.1.0rc2")
    assert not updates.is_newer("0.1.0a29", "0.1.0a29") and not updates.is_newer(None, "0.1.0a29")
    with pytest.raises(updates.UpdateCheckError):
        updates.latest_release(b'{"info": {}}', pre=True)


def test_a_check_names_what_is_newer_and_leaves_out_plugins_pypi_does_not_know():
    pypi = FakePyPI({"pymetrix": _page("0.1.0a29", "0.1.0a30"), "pymetrix-finance": _page("0.1.0a29", "0.1.0a30")})
    lab = Installed("pymetrix-labbook", "0.1.0a29")  # not on PyPI: a 404, left out
    result = updates.check([CORE, FINANCE, lab], opener=pypi, now=1000.0)
    assert result.error == "" and result.when == 1000.0
    assert result.updates == [Update("pymetrix", "0.1.0a29", "0.1.0a30"), Update("pymetrix-finance", "0.1.0a29", "0.1.0a30")]
    assert pypi.asked == ["pymetrix", "pymetrix-finance", "pymetrix-labbook"]
    assert result.versions == {"pymetrix": "0.1.0a29", "pymetrix-finance": "0.1.0a29", "pymetrix-labbook": "0.1.0a29"}
    assert updates.summary(result.updates) == ("pymetrix 0.1.0a30 is available (you have 0.1.0a29); also newer: "
                                               "pymetrix-finance 0.1.0a30")
    same = updates.check([CORE], opener=FakePyPI({"pymetrix": _page("0.1.0a29")}))
    assert same.updates == [] and same.error == ""
    assert CheckResult.from_json(result.to_json()) == result


def test_names_asked_about_come_from_a_fixed_rule():
    pypi = FakePyPI({})
    updates.check([Installed("numpy", "2.0"), Installed("pymetrix-x/../y", "1"), Installed("pymetrix-ok", "1")],
                  opener=pypi)
    assert pypi.asked == ["pymetrix-ok"]
    assert CheckResult.from_json(json.dumps({"updates": [{"name": "evil", "installed": "1", "latest": "2"}]})) is None
    assert CheckResult.from_json("not json") is None


@pytest.mark.parametrize("failure", [URLError("offline"), TimeoutError("timed out"), OSError("proxy"),
                                     HTTPError("u", 503, "Unavailable", {}, None), b"<html>not json"])
def test_a_check_that_cannot_reach_pypi_says_why(failure):
    pypi = FakePyPI({"pymetrix": failure, "pymetrix-finance": _page("0.1.0a30")})
    result = updates.check([CORE, FINANCE], opener=pypi)
    assert result.error.startswith("could not reach PyPI: ") and result.updates == []
    assert pypi.asked == ["pymetrix"]  # the plugins are not asked about once PyPI is out of reach


def test_once_a_day_and_only_with_the_same_packages_installed():
    day = updates.DAY
    assert updates.due(None, 5.0) and updates.due(0.0, day) and updates.due(100.0, 50.0)  # never, a day on, clock back
    assert not updates.due(0.0, day - 1)
    kept = CheckResult([], ["pymetrix"], "", 1000.0, {"pymetrix": "0.1.0a29"})
    assert updates.still_valid(kept, [CORE], 1000.0 + day / 2)
    assert not updates.still_valid(kept, [CORE], 1000.0 + day)
    assert not updates.still_valid(kept, [Installed("pymetrix", "0.1.0a30")], 1001.0)  # updated since
    assert not updates.still_valid(kept, [CORE, FINANCE], 1001.0)  # a plugin installed since
    assert not updates.still_valid(CheckResult(error="offline", when=1000.0), [CORE], 1001.0)


def test_not_now_keeps_quiet_about_that_version_only():
    result = CheckResult([Update("pymetrix", "0.1.0a29", "0.1.0a30")])
    assert updates.to_mention(result, {}) == result.updates
    assert updates.to_mention(result, {"pymetrix": "0.1.0a30"}) == []
    newer = CheckResult([Update("pymetrix", "0.1.0a29", "0.1.0a31")])
    assert updates.to_mention(newer, {"pymetrix": "0.1.0a30"}) == newer.updates
    assert updates.to_mention(None, {}) == []


def test_the_environment_variable_switches_the_check_off(monkeypatch):
    assert updates.switched_off()  # tests/conftest.py: never on in tests unless a test turns it on
    for value, off in (("1", True), ("true", True), ("yes", True), ("0", False), ("", False), ("off", False)):
        monkeypatch.setenv(updates.ENV, value)
        assert updates.switched_off() is off
    monkeypatch.delenv(updates.ENV)
    assert not updates.switched_off()


def test_the_real_request_is_refused_in_tests_and_off_its_sites():
    with pytest.raises(updates.UpdateCheckError, match="no network in tests"):
        updates.fetch("https://pypi.org/pypi/pymetrix/json")
    for url in ("http://pypi.org/pypi/pymetrix/json", "https://example.com/pypi/pymetrix/json",
                "https://pypi.org/pypi/pymetrix/json?who=me"):
        with pytest.raises(updates.UpdateCheckError, match="not a page"):
            updates.fetch(url)
    assert updates.user_agent() == f"pymetrix/{updates.__version__}"


def test_whats_new_is_the_versions_section_of_the_changelog_at_its_tag():
    changelog = ("# Changelog\n\n## Unreleased\n\n## 0.1.0a30: more (1 January 2027)\n\n### Added\n\n- **A thing.**\n\n"
                 "## 0.1.0a29: Get data (16 December 2026)\n\n- old\n")
    asked = []

    def github(url, timeout):
        asked.append(url)
        return changelog.encode()

    text = updates.whats_new("0.1.0a30", opener=github)
    assert asked == ["https://raw.githubusercontent.com/GeoffHeenan/pymetrix/v0.1.0a30/CHANGELOG.md"]
    assert text.startswith("## 0.1.0a30: more") and "A thing" in text and "old" not in text
    assert updates.changelog_section(changelog, "0.1.0a3") == ""  # not 0.1.0a30's
    with pytest.raises(updates.UpdateCheckError):
        updates.whats_new("0.1.0a31", opener=github)
    with pytest.raises(ValueError):  # only a version goes into the address
        updates.whats_new("../../evil", opener=github)


# -- the install plan ---------------------------------------------------------------------------------------------------

@pytest.fixture
def pip_here(monkeypatch, tmp_path):
    """Installed from PyPI with pip into a folder this account can write to, not in conda."""
    monkeypatch.setattr(updates, "_conda", lambda: False)
    monkeypatch.setattr(updates, "_has_pip", lambda: True)
    site = tmp_path / "site-packages"
    site.mkdir()
    return str(site)


def test_a_pip_install_upgrades_pymetrix_and_its_outdated_plugins_in_one_command(pip_here):
    core = Installed("pymetrix", "0.1.0a29", installer="pip", location=pip_here)
    finance = Installed("pymetrix-finance", "0.1.0a29", installer="pip", location=pip_here)
    guide = Installed("pymetrix-guide", "0.1.0a30", installer="pip", location=pip_here)  # up to date: not named
    found = [Update("pymetrix", "0.1.0a29", "0.1.0a30"), Update("pymetrix-finance", "0.1.0a29", "0.1.0a30")]
    plan = updates.plan(found, [core, finance, guide], python="/env/bin/python")
    assert plan.kind == "pip"
    assert plan.steps == [["/env/bin/python", "-m", "pip", "install", "--upgrade", "pymetrix==0.1.0a30",
                           "pymetrix-finance==0.1.0a30"]]
    assert plan.text == "/env/bin/python -m pip install --upgrade pymetrix==0.1.0a30 pymetrix-finance==0.1.0a30"
    spaced = updates.plan(found[:1], [core], python=r"C:\Program Files\Python\python.exe")
    assert spaced.text.startswith('"C:\\Program Files\\Python\\python.exe" -m pip')


def test_an_install_by_the_windows_setup_is_updated_with_pip_in_its_own_environment(pip_here, monkeypatch, tmp_path):
    """The setup (installer/windows) pip-installs into a virtual environment in the account's folder and marks it: the
    app's update is the same pip command, run with that environment's Python, and says where the install came from."""
    core = Installed("pymetrix", "0.1.0a29", installer="pip", location=pip_here)
    found = [Update("pymetrix", "0.1.0a29", "0.1.0a30")]
    env = tmp_path / "env"
    env.mkdir()
    monkeypatch.setattr(updates.sys, "prefix", str(env))
    assert not updates.from_windows_setup()
    assert "Windows" not in updates.plan(found, [core], python="py").why
    (env / updates.SETUP_MARKER).write_text("0.1.0a29", encoding="utf-8")
    assert updates.from_windows_setup()
    plan = updates.plan(found, [core], python=str(env / "Scripts" / "python.exe"))
    assert plan.kind == "pip" and "setup for Windows" in plan.why
    assert plan.steps == [[str(env / "Scripts" / "python.exe"), "-m", "pip", "install", "--upgrade", "pymetrix==0.1.0a30"]]


def test_an_editable_install_from_a_clone_offers_the_pull(tmp_path):
    clone = tmp_path / "pymetrix"
    (clone / ".git").mkdir(parents=True)
    (clone / "packages" / "pymetrix-finance").mkdir(parents=True)
    core = Installed("pymetrix", "0.1.0a29", editable=True, source=str(clone))
    finance = Installed("pymetrix-finance", "0.1.0a29", editable=True, source=str(clone / "packages" / "pymetrix-finance"))
    plan = updates.plan([Update("pymetrix", "0.1.0a29", "0.1.0a30")], [core, finance], python="py")
    assert plan.kind == "pull" and plan.root == str(clone.resolve())
    assert plan.steps == [["git", "-C", str(clone.resolve()), "pull", "--ff-only"]]
    assert plan.text == updates.shell_text(plan.steps[0])
    assert plan.reinstall == [["py", "-m", "pip", "install", "-e", str(clone)],
                              ["py", "-m", "pip", "install", "-e", str(clone / "packages" / "pymetrix-finance")]]


def test_conda_an_unwritable_folder_or_another_installer_shows_the_command_only(pip_here, monkeypatch):
    core = Installed("pymetrix", "0.1.0a29", installer="pip", location=pip_here)
    found = [Update("pymetrix", "0.1.0a29", "0.1.0a30")]
    command = "py -m pip install --upgrade pymetrix==0.1.0a30"
    monkeypatch.setattr(updates, "_conda", lambda: True)
    plan = updates.plan(found, [core], python="py")
    assert plan.kind == "command" and plan.steps == [] and plan.text == command and "conda" in plan.why
    monkeypatch.setattr(updates, "_conda", lambda: False)
    monkeypatch.setattr(updates, "_writable", lambda folder: False)
    plan = updates.plan(found, [core], python="py")
    assert plan.kind == "command" and plan.text == command and "cannot write" in plan.why
    monkeypatch.undo()
    monkeypatch.setattr(updates, "_conda", lambda: False)
    monkeypatch.setattr(updates, "_has_pip", lambda: True)
    plan = updates.plan(found, [Installed("pymetrix", "0.1.0a29", installer="uv", location=pip_here)], python="py")
    assert plan.kind == "command" and "uv" in plan.why
    plan = updates.plan(found, [Installed("pymetrix", "0.1.0a29", installer="pip", location="")], python="py")
    assert plan.kind == "command"  # where it is installed is not known: nothing is run
    monkeypatch.setattr(updates, "_has_pip", lambda: False)
    assert updates.plan(found, [core], python="py").kind == "command"


# -- the update helper --------------------------------------------------------------------------------------------------

class FakeShell:
    """pip and git, faked: each command's exit code and output, recorded."""

    def __init__(self, answers=None):
        self.answers, self.ran = answers or {}, []

    def __call__(self, command, show):
        self.ran.append(list(command))
        key = " ".join(command[:4]) if command[0] == "git" else command[2]
        code, output = self.answers.get(key, (0, "ok"))
        for line in output.splitlines():
            show(line)
        return code


def _plan_file(tmp_path, **plan):
    data = {"kind": "pip", "steps": [["py", "-m", "pip", "install", "--upgrade", "pymetrix==0.1.0a30"]],
            "text": "py -m pip install --upgrade pymetrix==0.1.0a30", "root": "", "reinstall": [],
            "restart": ["pyw", "-m", "pymetrix_app", str(tmp_path / "work.pymx")], "report": str(tmp_path / "report.json")}
    data.update(plan)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


def test_the_helper_waits_for_the_app_runs_pip_and_starts_the_app_again(tmp_path):
    from pymetrix_app import update_helper

    path, data = _plan_file(tmp_path)
    shell, started, shown = FakeShell(), [], []
    code = update_helper.main([str(path)], stdin=io.BytesIO(b""), runner=shell, starter=started.append, out=shown.append)
    assert code == 0
    assert shell.ran == data["steps"]
    assert started == [[*data["restart"], "--update-report", data["report"]]]  # the project that was open, again
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["summary"] == "installed" and "> py -m pip install" in report["output"]
    assert shown[0].startswith("PyMetrix update: waiting")


def test_the_helper_reports_a_failure_and_starts_the_app_as_it_was(tmp_path):
    from pymetrix_app import update_helper

    path, data = _plan_file(tmp_path)
    shell, started = FakeShell({"pip": (1, "ERROR: No matching distribution found for pymetrix==0.1.0a30")}), []
    code = update_helper.main([str(path)], stdin=io.BytesIO(b""), runner=shell, starter=started.append, out=lambda _: None)
    assert code == 1 and len(started) == 1 and started[0][-2:] == ["--update-report", data["report"]]
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert not report["ok"] and report["summary"] == "pip did not complete"
    assert "No matching distribution" in report["output"] and report["command"] == data["text"]


def test_the_helper_pulls_a_clone_and_reinstalls_only_what_changed_its_pyproject(tmp_path):
    from pymetrix_app import update_helper

    root = tmp_path / "clone"
    finance = root / "packages" / "pymetrix-finance"
    finance.mkdir(parents=True)
    reinstall = [["py", "-m", "pip", "install", "-e", str(root)], ["py", "-m", "pip", "install", "-e", str(finance)]]
    path, _ = _plan_file(tmp_path, kind="pull", steps=[["git", "-C", str(root), "pull", "--ff-only"]], root=str(root),
                         reinstall=reinstall, text=f"git -C {root} pull --ff-only")
    heads = iter(["aaaaaaaaaaaa", "bbbbbbbbbbbb"])

    def shell(command, show):
        ran.append(command)
        if command[3:4] == ["rev-parse"]:
            show(next(heads))
        elif command[3:4] == ["diff"]:
            show("packages/pymetrix-finance/pyproject.toml\nsrc/pymetrix/var.py")
        return 0

    ran, started = [], []
    assert update_helper.main([str(path)], stdin=io.BytesIO(b""), runner=shell, starter=started.append,
                              out=lambda _: None) == 0
    assert ["git", "-C", str(root), "pull", "--ff-only"] in ran
    assert reinstall[1] in ran and reinstall[0] not in ran  # the core's pyproject.toml did not change
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["summary"] == "updated aaaaaaaaa → bbbbbbbbb"


def test_the_helper_does_nothing_while_the_app_is_still_open(tmp_path):
    from pymetrix_app import update_helper

    read, write = os.pipe()
    stream = os.fdopen(read, "rb")
    try:
        assert update_helper.wait_for_app(stream, timeout=0.2) is False  # the app's end of the pipe is still open
        path, _ = _plan_file(tmp_path, wait=0.2)
        shell, started = FakeShell(), []
        assert update_helper.main([str(path)], stdin=stream, runner=shell, starter=started.append, out=lambda _: None) == 1
        assert shell.ran == [] and len(started) == 1
        assert "did not close" in json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["summary"]
    finally:
        os.close(write)  # the waiting threads see the end, then the stream is closed
        stream.close()
    assert update_helper.wait_for_app(io.BytesIO(b"anything the app wrote"), timeout=1.0) is True
