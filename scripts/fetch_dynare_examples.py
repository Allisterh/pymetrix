"""Download Dynare's fs2000 example, which packages/pymetrix-macro/tests/test_dynare_fs2000.py checks pymetrix against.

The model and data files are Dynare's (GPL), so the repository does not keep them, and the tests never download
anything: they read the files from the folder this script fills, and skip when they are not there. The files are
taken at the Dynare version the reference was made with (tests/fixtures/dynare-fs2000.json, ``source.tag``). CI runs
this script once and keeps the folder in its cache, so the comparison runs without asking git.dynare.org each time.

    python scripts/fetch_dynare_examples.py            # into ~/.pymetrix/dynare/<tag>, where the tests look
    python scripts/fetch_dynare_examples.py <folder>   # elsewhere; then set PYMETRIX_DYNARE_EXAMPLES=<folder>

Each file is checked against the SHA-256 recorded in the reference (``source.sha256``): a download that does not match
is refused, and a file already in the folder (a cached one) that does not match is downloaded again. Files that match
are kept, so a cached folder costs nothing.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "fixtures" / "dynare-fs2000.json"
FILES = ("fs2000.mod", "fs2000_data.m")
BASE = "https://git.dynare.org/Dynare/dynare/-/raw/{tag}/examples/{name}"


def tag() -> str:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))["source"]["tag"]


def checksums() -> dict[str, str]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))["source"].get("sha256", {})


def default_folder() -> Path:
    return Path.home() / ".pymetrix" / "dynare" / tag()


def fetch(folder: Path, tries: int = 3) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    expected = checksums()
    paths = []
    for name in FILES:
        path = folder / name
        if path.exists() and name in expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            print(f"{path}  does not match the recorded SHA-256: downloading it again")
            path.unlink()
        if not path.exists():
            url = BASE.format(tag=tag(), name=name)
            for attempt in range(1, tries + 1):
                try:
                    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - a fixed https URL
                        body = response.read()
                    break
                except OSError as exc:
                    if attempt == tries:
                        raise SystemExit(f"could not download {url}: {exc}") from exc
                    time.sleep(10 * attempt)
            got = hashlib.sha256(body).hexdigest()
            if name in expected and got != expected[name]:
                raise SystemExit(f"{url}: SHA-256 {got}, not the {expected[name]} recorded in {REFERENCE.name}")
            path.write_bytes(body)
        print(f"{path}  sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
        paths.append(path)
    return paths


if __name__ == "__main__":
    fetch(Path(sys.argv[1]) if len(sys.argv) > 1 else default_folder())
