"""Credentials are used, never kept: an API key given to a call (``read_vintages(..., api_key=...)``), typed in code
or echoed back by a provider stays out of the session's history, its script, a saved project, a result's provenance,
a problem report and every error message. A replay finds the key where the provider keeps it (the environment
variable, or ``connectors.set_api_key``). Every public function taking an argument named like a credential is
covered (``@api(secrets=...)``)."""

from __future__ import annotations

import ast
import io
import json
import zipfile
from pathlib import Path

import pytest

from pymetrix import connectors, feedback
from pymetrix._api import API_CALLS, SECRET_NAME, scrub_code, secret_literals
from pymetrix.calls import Call, call_of
from pymetrix.commands import Session, load_project, save_project
from pymetrix.vintages import VintageError, read_vintages

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "connectors"
FAKE = "FAKEKEY0000notarealkey1111aaaa"  # an obviously made-up key
ENV_FAKE = "FAKEENVKEY2222notarealkey3333bbb"


@pytest.fixture()
def alfred(monkeypatch, tmp_path):
    """ALFRED answered from the recorded response, no key kept anywhere; the URLs asked for."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        if "api.stlouisfed.org/fred/series/observations?series_id=GDPC1" in url:
            return (FIXTURES / "alfred_gdpc1.json").read_bytes()
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", None)
    yield asked
    connectors.set_api_key("fred", None)


def _texts_of_zip(data: bytes) -> str:
    """Every member of a zip (and of zips inside it), as text."""
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            body = z.read(name)
            if body[:2] == b"PK":
                out.append(_texts_of_zip(body))
            out.append(body.decode("utf-8", "replace"))
    return "\n".join(out)


def _everything(s: Session, tmp_path: Path) -> dict[str, str]:
    path = save_project(s, tmp_path / "keys.pymx")
    bundle = feedback.gather(s, "it broke", include=["script", "project", "environment"], error=RuntimeError(f"api_key={FAKE}"))
    return {
        "history code": "\n".join(r.code for r in s.history),
        "history calls": repr([r.call for r in s.history]),
        "history errors": "\n".join(str(r.error) for r in s.history),
        "script": s.script(),
        "project": _texts_of_zip(path.read_bytes()),
        "report": "\n".join(f.data.decode("utf-8", "replace") if f.data[:2] != b"PK" else _texts_of_zip(f.data)
                            for f in bundle.files),
    }


def test_a_key_given_to_a_call_is_used_and_never_kept(alfred, tmp_path):
    s = Session()
    s.run_code(f'gdp = read_vintages("GDPC1", api_key="{FAKE}")')
    assert f"api_key={FAKE}" in alfred[-1]  # used for the request
    step = s.history[-1]
    assert type(step.command).__name__ == "Call" and "api_key" not in step.command.arguments
    assert step.code == "gdp = read_vintages('GDPC1')"
    for where, text in _everything(s, tmp_path).items():
        assert FAKE not in text, where
    from pymetrix.saved import result_bytes

    saved = result_bytes(s.objects["gdp"], "gdp", call=call_of(s.objects["gdp"]))
    assert FAKE not in _texts_of_zip(saved)
    with zipfile.ZipFile(io.BytesIO(saved)) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        assert all(FAKE not in z.read(n).decode() for n in names)


def _without_vintage_copies(path: Path, to: Path) -> Path:
    """The project as saved before projects kept a copy of the vintages a step read (0.1.0a31): read again on opening."""
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(to, "w") as dst:
        for item in src.infolist():
            blob = src.read(item)
            if item.filename.startswith("vintages/"):
                continue
            if item.filename == "manifest.json":
                blob = json.dumps({k: v for k, v in json.loads(blob).items() if k != "vintage_reads"}).encode()
            elif item.filename == "commands.json":
                blob = json.dumps([{k: v for k, v in e.items() if k != "vintages"} for e in json.loads(blob)]).encode()
            dst.writestr(item, blob)
    return to


def test_a_replay_uses_the_key_kept_locally_or_says_how_to_set_one(alfred, tmp_path, monkeypatch):
    s = Session()
    s.run_code(f'gdp = read_vintages("GDPC1", api_key="{FAKE}")')
    saved = save_project(s, tmp_path / "replay.pymx")
    monkeypatch.setenv("FRED_API_KEY", ENV_FAKE)
    asked = len(alfred)
    from pymetrix.connectors import configure_cache

    configure_cache(enabled=False)  # ALFRED asked again, not its cached answer
    try:
        assert "gdp" in load_project(saved).objects and len(alfred) == asked  # the project's copy: ALFRED not asked
        opened = load_project(_without_vintage_copies(saved, tmp_path / "before.pymx"))  # no copy: read again
    finally:
        configure_cache(enabled=True)
    assert "gdp" in opened.objects
    assert len(alfred) > asked, "the step was replayed"
    assert all(FAKE not in url for url in alfred[asked:])
    assert all(ENV_FAKE in url for url in alfred[asked:])
    monkeypatch.delenv("FRED_API_KEY")
    with pytest.raises(VintageError, match="set FRED_API_KEY") as info:
        Call(function="pymetrix:read_vintages", arguments={"series": "GDPC1"}).invoke({})
    assert "set_api_key" in str(info.value)


def test_typed_code_keeps_no_key_as_text(alfred, tmp_path):
    s = Session()
    s.run_code(f'k = "{FAKE}"\ngdp = read_vintages("GDPC1", api_key=k)\nn = 1')
    assert s.history[-1].code.startswith("k = None\n")  # kept as typed code, its key taken out
    s.run_code(f'import pymetrix.connectors as c\nc.set_api_key("fred", "{FAKE}")')
    connectors.set_api_key("fred", None)
    with pytest.raises(RuntimeError, match="bad"):  # the step it records keeps no key, in its code or its error
        s.run_code(f'gdp2 = read_vintages("GDPC1", api_key="{FAKE}")\nraise RuntimeError("bad {FAKE}")')
    for where, text in _everything(s, tmp_path).items():
        assert FAKE not in text, where


def test_scrub_code_keeps_the_rest_as_typed():
    code = f"x = f(1,  api_key='{FAKE}')  # note\ny = g(token=\"abc12345\")\nset_api_key('fred', '{FAKE}')"
    found = secret_literals(code)
    assert found == {FAKE, "abc12345"}
    assert scrub_code(code, found) == "x = f(1,  api_key=None)  # note\ny = g(token=None)\nset_api_key('fred', None)"


def test_calls_saved_with_a_key_lose_it_when_read():
    nested = {"$call": {"function": "pymetrix:read_vintages", "version": 1, "receiver": None,
                        "arguments": {"series": "GDPC1", "api_key": FAKE}}}
    call = Call("pymetrix:read_vintages", 1, None, {"series": "GDPC1", "api_key": FAKE})
    assert "api_key" not in call.arguments and FAKE not in call.to_code()
    outer = Call("pymetrix:value", 1, None, {"value": [nested]})
    assert FAKE not in json.dumps(dict(outer.arguments))
    from pymetrix.calls import make_call

    assert "api_key" not in make_call("pymetrix:read_vintages", series="GDPC1", api_key=FAKE).arguments


def test_provider_errors_never_echo_the_key(alfred, monkeypatch):
    from pymetrix.ext import connectors as ext

    def refusing(url: str) -> bytes:
        return json.dumps({"error_code": 400, "error_message": f"Bad Request. The api_key {FAKE} is not registered ({url})"}).encode()

    monkeypatch.setattr(ext, "_get", refusing)
    with pytest.raises(VintageError) as info:
        read_vintages("GDPC1", api_key=FAKE)
    assert FAKE not in str(info.value) and "not registered" in str(info.value)

    def unreachable(url: str) -> bytes:
        raise ConnectionError(f"HTTP 400 Bad Request ({url})")

    monkeypatch.setattr(ext, "_get", unreachable)
    with pytest.raises(VintageError) as info:
        read_vintages("GDPC1", api_key=FAKE)
    assert FAKE not in str(info.value) and "api_key=***" in str(info.value)

    connectors.set_api_key("fred", FAKE)
    monkeypatch.setattr(ext, "_get", refusing)
    with pytest.raises(Exception) as info:  # FRED's search refusing the key
        connectors.search("fred", "gdp", refresh=True)
    assert FAKE not in str(info.value) and "FRED" in str(info.value)
    for entry in connectors.cache_entries("fred"):
        assert FAKE not in Path(entry["file"]).read_text()


def test_one_redaction_for_errors_and_reports(monkeypatch):
    monkeypatch.setenv("EXAMPLE_SERVICE_TOKEN", ENV_FAKE)
    text = (f"GET https://x.example/a?series=GDP&api_key={FAKE}&token=t0k3nvalue failed; Authorization: Bearer {FAKE}; "
            f'{{"password": "hunter2hunter2"}} and {ENV_FAKE}; read_vintages(api_key=None)')
    for out in (connectors._redact_secrets(text), feedback.redact(text)):
        assert FAKE not in out and "t0k3nvalue" not in out and "hunter2hunter2" not in out and ENV_FAKE not in out
        assert "series=GDP" in out and "api_key=None" in out


# -- every credential argument is covered ----------------------------------------------------------------------------


def _decorated_secrets(fn: ast.FunctionDef) -> set[str] | None:
    """The names an ``@api(..., secrets=(...))`` decorator lists; None when the function is not ``@api``."""
    for d in fn.decorator_list:
        if isinstance(d, ast.Call) and getattr(d.func, "id", getattr(d.func, "attr", "")) == "api":
            for kw in d.keywords:
                if kw.arg == "secrets":
                    return set(ast.literal_eval(kw.value))
            return set()
    return None


def test_every_credential_argument_of_a_recorded_call_is_a_secret():
    from pymetrix.plugins import load_all

    load_all()
    missing = [f"{cid}: {name}" for cid, spec in API_CALLS.items() for name in spec.signature.parameters
               if SECRET_NAME.search(name) and name not in spec.secrets]
    assert not missing, f"list these in @api(secrets=...): {missing}"
    assert API_CALLS["pymetrix:read_vintages"].secrets == {"api_key"}


def test_every_public_function_taking_a_credential_is_covered():
    """Across pymetrix and its packages: a public function with an argument named like a credential is a recorded call
    that lists it in ``secrets=`` (so it is never recorded), or one that is never recorded as a call (typed code
    holding its key as text is kept without it: ``scrub_code``)."""
    never_recorded = {("connectors.py", "set_api_key"), ("chat.py", "save_api_key")}
    not_credentials = {"metrics.py"}  # the app's layout: a spacing "token" is a design token's name
    files = [*(ROOT / "src").rglob("*.py"), *(ROOT / "packages").glob("*/src/**/*.py")]
    uncovered = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("_"):
                continue
            a = node.args
            hits = {p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs) if SECRET_NAME.search(p.arg)}
            if not hits or (path.name, node.name) in never_recorded or path.name in not_credentials:
                continue
            listed = _decorated_secrets(node)
            if listed is None or not hits <= listed:
                uncovered.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}({', '.join(sorted(hits))})")
    assert not uncovered, uncovered


def test_api_refuses_a_secret_that_is_not_an_argument():
    from pymetrix._api import api
    from pymetrix.errors import SpecificationError

    with pytest.raises(SpecificationError, match="no argument token"):
        @api("pymetrix_test:secretive", secrets=("token",))
        def secretive(api_key: str = "") -> None: ...


def test_secret_names():
    for name in ("api_key", "apikey", "token", "access_token", "password", "client_secret", "credentials", "API_KEY"):
        assert SECRET_NAME.search(name), name
    for name in ("key", "tokens_used", "secretary", "keys", "sort_key", "monkey"):
        assert not SECRET_NAME.search(name), name
