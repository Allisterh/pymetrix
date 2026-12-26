"""The connectors' limits on what they read: a download is capped (in chunks, with an error naming the address and the
limit), only https:// and http:// addresses are fetched, provider XML that declares a DOCTYPE is refused before
anything is expanded, an RTDSM workbook is unzipped only within its limits, and the new providers (ABS, BBK, ILO, UNSD,
philly://) are not asked while a project that is not trusted is opened, and a redirect away from the web is not
followed. Never the network: the connectors' opener is replaced, or a local server answers."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile

import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.ext import (
    browse_folders,
    canada,
    connector_search,
    safe_xml,
    sdmx_structure,
)
from pymetrix.ext import connectors as ext
from pymetrix.models.source_files import ReadOutsideProject, confined_to_project

NESTED_ENTITIES = b"""<?xml version="1.0"?>
<!DOCTYPE doc [
 <!ENTITY e "x">
 <!ENTITY e1 "&e;&e;&e;&e;&e;&e;&e;&e;&e;&e;">
 <!ENTITY e2 "&e1;&e1;&e1;&e1;&e1;&e1;&e1;&e1;&e1;&e1;">
 <!ENTITY e3 "&e2;&e2;&e2;&e2;&e2;&e2;&e2;&e2;&e2;&e2;">
]>
<message:Structure xmlns:message="urn:x"><Text>&e3;</Text></message:Structure>"""
EXTERNAL = b"""<?xml version="1.0"?>
<!DOCTYPE r [<!ENTITY x SYSTEM "file:///nonexistent">]><r>&x;</r>"""


class _Response:
    def __init__(self, body: bytes, length: str | None = None) -> None:
        self._body = io.BytesIO(body)
        self.headers = {} if length is None else {"Content-Length": length}
        self.sizes: list[int] = []

    def read(self, n: int = -1) -> bytes:
        self.sizes.append(n)
        return self._body.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture()
def limit():
    yield ext.set_download_limit
    ext.set_download_limit(None)


@pytest.fixture()
def answer(monkeypatch):
    """urlopen answers with the body given (and records the requests), never the network."""
    sent = []

    def use(body: bytes, length: str | None = None):
        def urlopen(request, timeout=None):
            sent.append(request)
            return _Response(body, length)

        monkeypatch.setattr(ext, "open_web", urlopen)
        return sent

    return use


# -- the download limit -------------------------------------------------------------------------------------------------


def test_download_limit_default_environment_and_setting(monkeypatch, limit):
    monkeypatch.delenv("PYMETRIX_MAX_DOWNLOAD_MB", raising=False)
    assert ext.download_limit() == ext.MAX_DOWNLOAD_MB * 2**20
    monkeypatch.setenv("PYMETRIX_MAX_DOWNLOAD_MB", "1.5")
    assert ext.download_limit() == int(1.5 * 2**20)
    limit(2)
    assert ext.download_limit() == 2 * 2**20  # the session's setting wins
    limit(None)
    assert ext.download_limit() == int(1.5 * 2**20)
    with pytest.raises(SpecificationError):
        limit(0)
    monkeypatch.setenv("PYMETRIX_MAX_DOWNLOAD_MB", "lots")
    with pytest.raises(SpecificationError, match="PYMETRIX_MAX_DOWNLOAD_MB"):
        ext.download_limit()


def test_get_reads_in_chunks_within_the_limit(answer, limit):
    limit(1)
    body = b"x" * (300 * 1024)
    answer(body)
    assert ext._get("https://data.example.org/a.csv") == body


def test_get_refuses_an_answer_over_the_limit_while_reading(answer, limit):
    limit(0.25)
    answer(b"x" * (2**20))  # no Content-Length: refused once more than the limit has come
    with pytest.raises(ext.DownloadTooLarge, match=r"https://data\.example\.org/big\.csv.*0\.25 MB") as caught:
        ext._get("https://data.example.org/big.csv")
    assert isinstance(caught.value, ConnectionError)


def test_get_refuses_a_declared_length_over_the_limit_before_reading(limit):
    limit(1)
    response = _Response(b"", length=str(5 * 2**20))
    with pytest.raises(ext.DownloadTooLarge):
        ext.read_limited(response, "https://data.example.org/big.csv")
    assert response.sizes == []  # nothing read


def test_the_limit_error_leaves_out_an_api_key(answer, limit):
    limit(0.001)
    answer(b"x" * 4096)
    with pytest.raises(ext.DownloadTooLarge) as caught:
        ext._get("https://api.stlouisfed.org/fred/series/observations?series_id=GDPC1&api_key=abcdef0123456789")
    assert "abcdef0123456789" not in str(caught.value)


def test_statistics_canada_fetch_is_capped_too(answer, limit):
    limit(0.001)
    answer(b"[" + b"1," * 4096 + b"1]")
    with pytest.raises(ext.DownloadTooLarge):
        canada._fetch("https://www150.statcan.gc.ca/t1/wds/rest/getAllCubesListLite")


@pytest.mark.parametrize("url", ["file:///nonexistent", "ftp://example.org/x", "data:text/plain,hello"])
def test_only_web_addresses_are_fetched(answer, url):
    sent = answer(b"never")
    with pytest.raises(SpecificationError, match="https://"):
        ext._get(url)
    with pytest.raises(SpecificationError, match="https://"):
        canada._fetch(url)
    assert sent == []


@pytest.mark.parametrize("target", ["ftp://127.0.0.1:9/x.csv", "file:///nonexistent"])
def test_a_redirect_away_from_the_web_is_not_followed(monkeypatch, target):
    # a data service that answers with a redirect to ftp:// (which urllib would follow) or file://: refused, and no
    # FTP connection is tried; a local server, never the network
    import http.server
    import threading
    import urllib.request

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    tried = []

    def ftp_open(self, request):
        tried.append(request.full_url)
        raise OSError("not here")

    monkeypatch.setattr(urllib.request.FTPHandler, "ftp_open", ftp_open)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/data.csv"
        for fetch in (ext._get, canada._fetch):
            with pytest.raises(ConnectionError, match="not allowed"):
                fetch(url)
    finally:
        server.shutdown()
        server.server_close()
    assert tried == []


def test_a_registered_provider_is_a_web_address():
    with pytest.raises(SpecificationError, match="https://"):
        ext.register_sdmx_provider("LOCAL", "file:///tmp/{flow}/{key}")
    with pytest.raises(SpecificationError, match="https://"):
        ext.register_sdmx_provider("LOCAL", "https://x.example.org/{flow}/{key}", structure_url="file:///tmp")
    assert "LOCAL" not in ext.sdmx_providers()


@pytest.mark.parametrize("name", ["", "MY/CB", "MY CB", "MY:CB", "MY?CB"])
def test_a_provider_is_named_as_an_address_can_name_it(name):
    # sdmx://MY/CB/FLOW/KEY would ask provider MY: a name an address cannot hold is refused, not kept unreachable
    with pytest.raises(SpecificationError, match="provider's name"):
        ext.register_sdmx_provider(name, "https://x.example.org/{flow}/{key}")
    assert name.upper() not in ext.sdmx_providers()


# -- provider XML -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [NESTED_ENTITIES, EXTERNAL, NESTED_ENTITIES.decode()])
def test_xml_with_a_doctype_is_refused(payload):
    with pytest.raises(safe_xml.RefusedXML, match="DOCTYPE"):
        safe_xml.fromstring(payload)
    with pytest.raises(ET.ParseError):  # what the callers already catch
        safe_xml.fromstring(payload)


def test_xml_without_a_doctype_parses_as_elementtree_does():
    text = b'<?xml version="1.0" encoding="UTF-8"?><m:S xmlns:m="urn:m"><m:T a="1">caf\xc3\xa9</m:T></m:S>'
    root = safe_xml.fromstring(text)
    assert root.tag == "{urn:m}S" and root[0].text == "café" and root[0].attrib == {"a": "1"}
    with pytest.raises(ET.ParseError):
        safe_xml.fromstring(b"<a><b></a>")


def test_sdmx_xml_answers_with_a_doctype_are_refused(monkeypatch):
    monkeypatch.setattr(ext, "_get", lambda url, headers=None: NESTED_ENTITIES)
    with pytest.raises(ET.ParseError, match="DOCTYPE"):
        ext.read_sdmx("sdmx://ECB/EXR/M.USD.EUR.SP00.A")
    with pytest.raises(ET.ParseError, match="DOCTYPE"):
        browse_folders.parse_categories(NESTED_ENTITIES)
    with pytest.raises(ET.ParseError, match="DOCTYPE"):
        connector_search.SdmxSearch().dataflows("ABS", lambda url, kind="metadata": NESTED_ENTITIES)


def test_the_search_and_structure_modules_parse_through_the_guard():
    import inspect

    for module in (ext, connector_search, sdmx_structure, browse_folders):
        assert "ET.fromstring(" not in inspect.getsource(module), module.__name__


# -- RTDSM workbooks ----------------------------------------------------------------------------------------------------


def _zip(parts: dict[str, bytes], compression=zipfile.ZIP_DEFLATED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    return out.getvalue()


def test_a_workbook_that_would_unzip_too_far_is_refused(monkeypatch):
    from pymetrix.ext import philly

    monkeypatch.setattr(philly, "MAX_WORKBOOK_MB", 1)
    large = _zip({"xl/worksheets/sheet1.xml": b"\0" * (4 * 2**20)})  # 4 MB of zeros, a few kilobytes zipped
    assert len(large) < 64 * 1024
    with pytest.raises(SpecificationError, match="unzip"):
        philly.parse_workbook(large, "ROUTPUT")


def test_a_workbook_of_too_many_parts_is_refused(monkeypatch):
    from pymetrix.ext import philly

    monkeypatch.setattr(philly, "MAX_WORKBOOK_PARTS", 10)
    many = _zip({f"xl/p{i}.bin": b"" for i in range(11)})
    with pytest.raises(SpecificationError, match="parts"):
        philly.parse_workbook(many, "ROUTPUT")


def test_a_workbook_whose_xml_declares_a_doctype_is_refused():
    from pymetrix.ext import philly

    with pytest.raises(SpecificationError, match="DOCTYPE"):
        philly.parse_workbook(_zip({"[Content_Types].xml": b"<Types/>", "xl/worksheets/sheet1.xml": NESTED_ENTITIES}), "ROUTPUT")


def test_what_is_not_a_workbook_is_refused_before_openpyxl():
    from pymetrix.ext import philly

    with pytest.raises(SpecificationError, match="not an xlsx"):
        philly.parse_workbook(b"<html>not found</html>", "ROUTPUT")


def test_a_real_workbook_still_reads():
    openpyxl = pytest.importorskip("openpyxl")
    from pymetrix.ext import philly

    book = openpyxl.Workbook()
    book.active.append(["DATE", "ROUTPUT65Q4", "ROUTPUT66Q1"])
    book.active.append(["1965:Q1", 600.0, 601.0])
    out = io.BytesIO()
    book.save(out)
    frame = philly.parse_workbook(out.getvalue(), "ROUTPUT")
    assert list(frame.columns) == ["1965Q4", "1966Q1"]


EXCEL_VML = b"""<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office">
 <o:shapelayout v:ext="edit"><o:idmap v:ext="edit" data="1"/></o:shapelayout>
 <v:shape id="_x0000_s1025" type="#_x0000_t202"><v:fill color2="#ffffe1"/><v:shadow on="t" obscured="t"/>
  <x:ClientData ObjectType="Note"><x:MoveWithCells/><x:SizeWithCells/><x:Anchor>
    2, 15, 0, 10, 4, 15, 4, 4</x:Anchor><x:AutoFill>False</x:AutoFill><x:Row>1</x:Row><x:Column>1</x:Column>
  </x:ClientData></v:shape><br>
</xml>"""  # as Excel writes it: an undeclared prefix (x:) and an open <br>, so not well-formed XML


def _with_comment(vml: bytes) -> bytes:
    """A workbook with a cell comment (openpyxl writes its box as a VML part), the VML replaced by ``vml``."""
    openpyxl = pytest.importorskip("openpyxl")
    from openpyxl.comments import Comment

    book = openpyxl.Workbook()
    book.active.append(["DATE", "ROUTPUT65Q4", "ROUTPUT66Q1"])
    book.active.append(["1965:Q1", 600.0, 601.0])
    book.active["B2"].comment = Comment("revised", "RTDSM")
    out = io.BytesIO()
    book.save(out)
    with zipfile.ZipFile(io.BytesIO(out.getvalue())) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    names = [name for name in parts if name.endswith(".vml")]
    assert names  # the comment's legacy drawing
    return _zip({**parts, **dict.fromkeys(names, vml)})


def test_a_workbook_with_excels_comments_reads():
    """The RTDSM's workbooks have cell comments, whose VML Excel writes not well formed: openpyxl never parses it,
    so only a DOCTYPE or entities refuse it."""
    from pymetrix.ext import philly

    frame = philly.parse_workbook(_with_comment(EXCEL_VML), "ROUTPUT")
    assert list(frame.columns) == ["1965Q4", "1966Q1"] and frame.iloc[0].tolist() == [600.0, 601.0]
    with pytest.raises(SpecificationError, match="DOCTYPE"):
        philly.parse_workbook(_with_comment(NESTED_ENTITIES), "ROUTPUT")
    with pytest.raises(SpecificationError, match="DOCTYPE"):
        philly.parse_workbook(_with_comment(b'<!doctype xml [<!ENTITY a "b">]>' + EXCEL_VML), "ROUTPUT")
    with pytest.raises(SpecificationError, match="DOCTYPE"):
        philly.parse_workbook(_with_comment(b"<!DOCTYPE x>".decode().encode("utf-16") + EXCEL_VML), "ROUTPUT")


# -- a project that is not trusted ------------------------------------------------------------------------------------


@pytest.mark.parametrize("address", ["sdmx://ABS/CPI/1.10001.10.50.Q", "sdmx://BBK/BBEX3/M.USD.EUR.BB.AC.A01",
                                     "sdmx://ILO/DF_UNE_2EAP_SEX_AGE_RT/AUS.A", "sdmx://UNSD/IAEG-SDGs,DF_SDG_GLH/A",
                                     "philly://ROUTPUT", "ecb-rtd://Q.S0.S.G_GDPM_TO_C.E",
                                     "oecd-rev://USA.Q.B1GQ_Q", "bbk-rt://Q.DE.Y.A.AG1.CA010.A.I", "ons-rt://ABMI",
                                     "boc-rt://GDP", "statcan-rt://GDP"])
def test_new_providers_are_not_asked_from_a_project_that_is_not_trusted(answer, address):
    from pymetrix.ext import bbk_rt, boc_rt, ecb_rtd, oecd_rev, ons_rt, philly, statcan_rt

    sent = answer(b"never")
    reader = {"philly": philly.read_philly, "ecb-rtd": ecb_rtd.read_ecb_rtd, "oecd-rev": oecd_rev.read_oecd_rev,
              "bbk-rt": bbk_rt.read_bbk_rt, "ons-rt": ons_rt.read_ons_rt,
              "boc-rt": boc_rt.read_boc_rt, "statcan-rt": statcan_rt.read_statcan_rt}.get(address.split("://")[0], ext.read_sdmx)
    with confined_to_project():
        with pytest.raises(ReadOutsideProject):
            Dataset.read(address)
        with pytest.raises(ReadOutsideProject):
            reader(address)  # the connector's own fetch refuses too, not only Dataset.read
    assert sent == []


def test_philly_vintages_are_not_asked_from_a_project_that_is_not_trusted(answer, monkeypatch, tmp_path):
    from pymetrix.vintages import read_vintages

    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path))
    sent = answer(b"never")
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("philly://ROUTPUT", cache=False)
    assert sent == []
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E", cache=False)
    assert sent == []
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("oecd-rev://USA.Q.B1GQ_Q", cache=False)
    assert sent == []
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I", cache=False)
    assert sent == []
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("ons-rt://ABMI", cache=False)
    assert sent == []
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("boc-rt://GDP", cache=False)
    assert sent == []
    with confined_to_project(), pytest.raises(ReadOutsideProject):
        read_vintages("statcan-rt://GDP", cache=False)
    assert sent == []


def test_the_cache_keeps_the_limit_errors_type_without_the_key(limit, monkeypatch):
    """A provider's answer over the limit, fetched through the connectors' cache, is still a DownloadTooLarge (so the
    caller and Get data can say so), and its message still leaves out the key."""
    from pymetrix import connectors as C

    def transport(url):
        raise ext._too_large(url, 1024)

    url = "https://api.stlouisfed.org/fred/series/search?search_text=gdp&api_key=abcdef0123456789"
    with pytest.raises(ext.DownloadTooLarge) as caught:
        C._cached_fetch("fred", url, "search", refresh=True, transport=transport)
    assert "abcdef0123456789" not in str(caught.value) and "download limit" in str(caught.value)

    class Picky(ConnectionError):
        def __init__(self, message, code):
            super().__init__(message)

    def picky(url):
        raise Picky(f"refused {url}", 7)

    with pytest.raises(ConnectionError) as caught:  # a type that cannot be made from a message: a plain ConnectionError
        C._cached_fetch("fred", url, "search", refresh=True, transport=picky)
    assert "abcdef0123456789" not in str(caught.value)
