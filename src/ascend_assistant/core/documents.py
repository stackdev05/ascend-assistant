"""Reads the text of a résumé file (PDF or Word .docx), on this PC.

The text goes into an editable field; the file itself is not kept. Nothing about the file is
logged: no name, no path, no text.
"""

from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

log = logging.getLogger(__name__)

FILE_FILTER = "PDF or Word (*.pdf *.docx *.doc)"  # .doc gets a message that says what to do
MAX_FILE_MB = 10
MAX_PAGES = 50
MAX_XML_BYTES = 50_000_000  # unpacked size of a .docx's text

OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # old .doc files, and password-protected .docx files
DAMAGED = "This file couldn't be read. It may be damaged."
PROTECTED = "This file is protected with a password. Save a copy without one, then upload that."
OLD_WORD = ("Old Word files (.doc) can't be read. Open it in Word, save it as .docx or PDF, "
            "then upload that.")
UNSUPPORTED = "Choose a PDF or a Word (.docx) file."
TOO_LARGE = f"This file is too large. The limit is {MAX_FILE_MB} MB."
TOO_LONG = f"This PDF is too long. The limit is {MAX_PAGES} pages."
NO_TEXT = ("No text was found in this file. If it is a scan or a picture, paste the text "
           "instead.")


class DocumentError(Exception):
    """str() is a message for the user."""


def extract_text(path: str | Path) -> str:
    """The file's text. Raises DocumentError."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".doc":
        raise DocumentError(OLD_WORD)
    if kind not in (".pdf", ".docx"):
        raise DocumentError(UNSUPPORTED)
    try:
        if path.stat().st_size > MAX_FILE_MB * 1_000_000:
            raise DocumentError(TOO_LARGE)
        text = _tidy(_pdf_text(path) if kind == ".pdf" else _docx_text(path))
    except DocumentError:
        raise
    except Exception as e:  # noqa: BLE001 - whatever a damaged file makes the parsers raise
        log.warning("documents: cannot read a %s file: %s", kind, type(e).__name__)
        raise DocumentError(DAMAGED) from e
    if not text:
        raise DocumentError(NO_TEXT)
    return text


def _tidy(text: str) -> str:
    # Broken fonts in a PDF can give characters that can't be saved as UTF-8.
    text = text.replace("\0", "").encode("utf-8", "ignore").decode("utf-8")
    lines = [line.rstrip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _pdf_text(path: Path) -> str:
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, FileNotDecryptedError

    logging.getLogger("pypdf").setLevel(logging.CRITICAL + 1)  # its messages can quote the file
    try:
        with path.open("rb") as f:
            reader = PdfReader(f)
            if reader.is_encrypted and not reader.decrypt(""):  # "" opens "no editing" files
                raise DocumentError(PROTECTED)
            if len(reader.pages) > MAX_PAGES:
                raise DocumentError(TOO_LONG)
            return "\n\n".join(page.extract_text() for page in reader.pages)
    except (DependencyError, FileNotDecryptedError) as e:
        raise DocumentError(PROTECTED) from e


def _docx_text(path: Path) -> str:
    with path.open("rb") as f:
        if f.read(4) == OLE_MAGIC:
            raise DocumentError(PROTECTED)
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(_main_part(z))
        if info.file_size > MAX_XML_BYTES:
            raise DocumentError(TOO_LARGE)
        root = ElementTree.fromstring(z.read(info))
    paragraphs: list[list[str]] = []
    _collect(root, [], paragraphs)
    return "\n".join("".join(p) for p in paragraphs)


def _main_part(z: zipfile.ZipFile) -> str:
    """Usually word/document.xml, but Word on the web names it differently."""
    for rel in ElementTree.fromstring(z.read("_rels/.rels")):
        if rel.get("Type", "").endswith("/officeDocument"):
            return rel.get("Target", "").lstrip("/")
    return "word/document.xml"


def _collect(element, line: list[str], paragraphs: list[list[str]]) -> None:
    """Paragraphs in reading order, including those in tables and text boxes."""
    for child in element:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            new: list[str] = []
            paragraphs.append(new)
            _collect(child, new, paragraphs)
        elif tag == "t":
            line.append(child.text or "")
        elif tag == "tab":
            line.append("\t")
        elif tag in ("br", "cr"):
            line.append("\n")
        elif tag == "noBreakHyphen":
            line.append("-")
        elif tag == "pPr":  # formatting; only "this is a list item" matters
            if any(e.tag.endswith("}numPr") for e in child):
                line.append("- ")
        elif tag != "Fallback":  # a second copy of a text box, for old Word versions
            _collect(child, line, paragraphs)
