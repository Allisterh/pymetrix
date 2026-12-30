"""The add-ins page's data for PyMetrix's setup for Windows, worked out when the setup is built.

Run by .github/workflows/windows-installer.yml with the setup's own pinned Python (the standalone CPython the setup
installs, so pip resolves for that Python on win_amd64), from the repository's root:

    <python> -I installer/windows/plugins.py <pymetrix version> <output folder>

It resolves against PyPI, with pip's resolver (``pip install --dry-run --report``):

- the base, always installed: ``pymetrix[qt]==<version>`` and the libraries of ``pymetrix[all]`` that are not plugins
  (linearmodels, arch, scikit-learn, the report writers and so on), as the setup installed before it had the page;
- every first-party plugin published on PyPI (the folders in packages/, but pymetrix-timeseriesdesk, which is not on PyPI),
  at its newest release that installs beside this pymetrix, whether or not ``[all]`` names it;
- all of them together, whose versions become the setup's constraints file, so that what the setup installs is what
  was measured here (and the same on every computer, for this setup);
- then, under those constraints, the base alone and the base with each plugin: a plugin brings what it adds to the base.

Each file pip would install is downloaded once (to ``<output>/cache``) to measure it: the download, and the installed
size as the wheel's files unpacked plus the bytecode pip compiles for its .py files (estimated as their size again).

It writes to <output>: plugins.inc (Pascal for the setup's [Code]: the packages, their sizes, the plugins),
requirements-base.txt, constraints.txt and plugins.json (the same data, for the workflow's checks and for reading).
Only the standard library and pip are used.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[2]
LEFT_OUT = {"pymetrix-timeseriesdesk"}  # not on PyPI: TimeSeriesDesk itself installs from its repository
TRIES = 6  # a plugin's newest releases tried, newest first, until one installs beside this pymetrix
PYC = 1.0  # bytecode written by pip, as a share of the .py files' size


def pypi(name: str, version: str | None = None) -> dict | None:
    url = f"https://pypi.org/pypi/{name}/json" if version is None else f"https://pypi.org/pypi/{name}/{version}/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pymetrix-setup-build"}), timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def releases(page: dict) -> list[str]:
    """The releases with files that are not yanked, newest first."""
    found = []
    for text, files in page["releases"].items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if files and not all(f.get("yanked") for f in files):
            found.append(version)
    return [str(v) for v in sorted(found, reverse=True)]


def dry_run(requirements: list[str], constraints: Path | None = None) -> dict | None:
    """pip's report of what ``pip install <requirements>`` would install into an empty environment, or None."""
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "report.json"
        command = [sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
                   "--disable-pip-version-check", "--no-input", "--report", str(report)]
        if constraints is not None:
            command += ["-c", str(constraints)]
        done = subprocess.run(command + requirements, capture_output=True, text=True)
        if done.returncode != 0:
            print(f"  (does not resolve: {' '.join(requirements[-1:])}: {done.stderr.strip().splitlines()[-1:]})")
            return None
        return json.loads(report.read_text(encoding="utf-8"))


def names(report: dict) -> dict[str, str]:
    return {canonicalize_name(item["metadata"]["name"]): item["metadata"]["version"] for item in report["install"]}


def measure(url: str, cache: Path) -> tuple[int, int]:
    """(download bytes, installed bytes) of the file at ``url``."""
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / url.rsplit("/", 1)[-1].split("#", 1)[0]
    if not file.is_file():
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pymetrix-setup-build"}), timeout=600) as r:
            file.write_bytes(r.read())
    size = file.stat().st_size
    if not file.name.endswith(".whl"):
        return size, size * 3  # an sdist, built at install time: a rough guess
    with zipfile.ZipFile(file) as wheel:
        unpacked = sum(i.file_size for i in wheel.infolist())
        py = sum(i.file_size for i in wheel.infolist() if i.filename.endswith(".py"))
    return size, int(unpacked + PYC * py)


def pascal(text: str) -> str:
    return "'" + " ".join(text.split()).replace("'", "''") + "'"


def main(argv: list[str]) -> int:
    version, out = argv[0], Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    core = pypi("pymetrix", version)
    if core is None:
        raise SystemExit(f"pymetrix {version} is not on PyPI")

    # the base: pymetrix[qt] and the libraries of [all] that are not plugins
    base = [f"pymetrix[qt]=={version}"]
    for line in core["info"]["requires_dist"] or []:
        req = Requirement(line)
        if req.marker is None or canonicalize_name(req.name).startswith("pymetrix-"):
            continue
        if req.marker.evaluate({"extra": "all"}) and not req.marker.evaluate({"extra": ""}):
            base.append(f"{req.name}{''.join('[' + ','.join(sorted(req.extras)) + ']' if req.extras else '')}{req.specifier}")
    print("base:", base)

    # the plugins on PyPI, each at its newest release that installs beside this pymetrix
    plugins = []
    for folder in sorted((ROOT / "packages").glob("pymetrix-*")):
        name = folder.name
        if name in LEFT_OUT:
            continue
        page = pypi(name)
        if page is None:
            print(f"{name}: not on PyPI")
            continue
        for release in releases(page)[:TRIES]:
            if dry_run(base + [f"{name}=={release}"]) is not None:
                info = (pypi(name, release) or page)["info"]
                plugins.append({"name": name, "version": release, "summary": info.get("summary") or ""})
                print(f"{name} {release}: {info.get('summary')}")
                break
        else:
            print(f"{name}: no release of the newest {TRIES} installs beside pymetrix {version}; left out")

    # all of them together: the versions the setup installs (its constraints)
    joint = dry_run(base + [f"{p['name']}=={p['version']}" for p in plugins])
    if joint is None:
        raise SystemExit("the base and all the plugins together do not resolve")
    pins = names(joint)
    constraints = out / "constraints.txt"
    constraints.write_text("".join(f"{n}=={v}\n" for n, v in sorted(pins.items())), encoding="utf-8")
    (out / "requirements-base.txt").write_text("".join(r + "\n" for r in base), encoding="utf-8")

    sizes = {}
    for item in joint["install"]:
        n = canonicalize_name(item["metadata"]["name"])
        sizes[n] = measure(item["download_info"]["url"], out / "cache")

    base_set = set(names(dry_run(base, constraints) or {"install": []}))
    if not base_set:
        raise SystemExit("the base does not resolve under the constraints")
    for p in plugins:
        report = dry_run(base + [f"{p['name']}=={p['version']}"], constraints)
        if report is None:
            raise SystemExit(f"{p['name']} does not resolve under the constraints")
        adds = sorted(set(names(report)) - base_set)
        p["packages"] = [canonicalize_name(p["name"])] + [n for n in adds if n != canonicalize_name(p["name"])]
        p["download_kb"] = sum(sizes[n][0] for n in p["packages"]) // 1024
        p["installed_kb"] = sum(sizes[n][1] for n in p["packages"]) // 1024
        print(f"{p['name']}: adds {p['packages']} ({p['installed_kb'] // 1024} MB installed)")

    data = {
        "pymetrix": version,
        "base": {"requirements": base, "packages": sorted(base_set),
                 "download_kb": sum(sizes[n][0] for n in base_set) // 1024,
                 "installed_kb": sum(sizes[n][1] for n in base_set) // 1024},
        "plugins": plugins,
        "packages": {n: {"version": pins[n], "download_kb": d // 1024, "installed_kb": i // 1024}
                     for n, (d, i) in sorted(sizes.items())},
    }
    (out / "plugins.json").write_text(json.dumps(data, indent=1), encoding="utf-8")

    extra = sorted({n for p in plugins for n in p["packages"]})
    lines = ["{ Written by installer/windows/plugins.py when the setup was built: do not edit. }",
             "procedure LoadData;",
             "begin",
             f"  BaseDownloadKB := {data['base']['download_kb']};",
             f"  BaseInstalledKB := {data['base']['installed_kb']};",
             f"  SetArrayLength(Packages, {len(extra)});"]
    for i, n in enumerate(extra):
        d = data["packages"][n]
        lines.append(f"  Packages[{i}].Name := {pascal(n)}; Packages[{i}].Version := {pascal(d['version'])}; "
                     f"Packages[{i}].DownloadKB := {d['download_kb']}; Packages[{i}].InstalledKB := {d['installed_kb']};")
    lines.append(f"  SetArrayLength(Plugins, {len(plugins)});")
    for i, p in enumerate(plugins):
        lines.append(f"  Plugins[{i}].Name := {pascal(p['name'])}; Plugins[{i}].Version := {pascal(p['version'])}; "
                     f"Plugins[{i}].Summary := {pascal(p['summary'])}; "
                     f"Plugins[{i}].Packages := {pascal(',' + ','.join(p['packages']) + ',')}; "
                     f"Plugins[{i}].InstalledKB := {p['installed_kb']};")
    lines.append("end;")
    (out / "plugins.inc").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(f"base: {data['base']['installed_kb'] // 1024} MB installed; {len(plugins)} plugins; "
          f"all: {(data['base']['installed_kb'] + sum(data['packages'][n]['installed_kb'] for n in extra)) // 1024} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
