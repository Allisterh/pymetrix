"""XML from a data service, parsed with no document type declaration: ``fromstring`` is ``ElementTree.fromstring`` for
a document that declares no DOCTYPE (so no entities, internal or external), and refuses one that does.

SDMX-ML, the World Bank's XML and the other answers read here never declare one; a declaration is refused before
anything is expanded (a first pass with expat stops at it), so ``ElementTree`` only ever sees documents without one.
The refusal is an ``ElementTree.ParseError`` (``RefusedXML``), which the callers already treat as an answer that could
not be read. ``check`` does the first pass alone, for XML read by another library (a workbook's parts).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import IO
from xml.parsers import expat

__all__ = ["RefusedXML", "check", "fromstring"]

_CHUNK = 1 << 16


class RefusedXML(ET.ParseError):
    """XML that declares a document type (and so may declare entities): not read."""


def _guard() -> expat.XMLParserType:
    parser = expat.ParserCreate()

    def refuse(*_: object) -> None:
        raise RefusedXML("the XML declares a DOCTYPE or entities: not read")

    parser.StartDoctypeDeclHandler = refuse
    parser.EntityDeclHandler = refuse
    parser.UnparsedEntityDeclHandler = refuse
    parser.ExternalEntityRefHandler = refuse
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    return parser


def check(source: bytes | str | IO[bytes], what: str = "the XML") -> None:
    """Raise ``RefusedXML`` if ``source`` (a document, or a binary file to read in chunks) declares a document type;
    ``ET.ParseError`` if it is not well formed."""
    parser = _guard()
    try:
        if isinstance(source, bytes | str):
            parser.Parse(source, True)
            return
        while chunk := source.read(_CHUNK):
            parser.Parse(chunk, False)
        parser.Parse(b"", True)
    except RefusedXML:
        raise RefusedXML(f"{what} declares a DOCTYPE or entities: not read") from None
    except expat.ExpatError as exc:
        error = ET.ParseError(f"{what} is not well-formed XML: {expat.ErrorString(exc.code)}")
        error.code, error.position = exc.code, (exc.lineno, exc.offset)
        raise error from None


def fromstring(text: bytes | str, what: str = "the XML") -> ET.Element:
    """``ElementTree.fromstring(text)``, for a document that declares no document type (``RefusedXML`` otherwise)."""
    check(text, what)
    return ET.fromstring(text)
