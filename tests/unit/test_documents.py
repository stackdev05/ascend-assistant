"""Reading a résumé file, and Upload in Settings → Prompts."""

import zipfile

import pytest
from pypdf import PdfReader, PdfWriter
from PySide6.QtCore import QPointF
from PySide6.QtGui import QPainter, QPdfWriter
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ascend_assistant import selftest
from ascend_assistant.config import settings as sm
from ascend_assistant.core import documents as doc
from ascend_assistant.ui.settings_panel import PromptSection

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def make_pdf(path, *pages):
    writer = QPdfWriter(str(path))
    painter = QPainter(writer)
    for i, lines in enumerate(pages):
        if i:
            writer.newPage()
        for n, line in enumerate(lines):
            painter.drawText(QPointF(500, 500 + 400 * n), line)
    painter.end()
    return path


def make_docx(path, body, part="word/document.xml"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("_rels/.rels", f"<Relationships><Relationship Type='x/officeDocument' "
                                  f"Target='/{part}'/></Relationships>")
        z.writestr(part, f"<w:document xmlns:w='{W}' xmlns:mc='{MC}'><w:body>{body}</w:body>"
                         "</w:document>")
    return path


def para(text, props=""):
    return f"<w:p>{props}<w:r><w:t>{text}</w:t></w:r></w:p>"


def problem(path) -> str:
    with pytest.raises(doc.DocumentError) as e:
        doc.extract_text(path)
    return str(e.value)


# --- reading --------------------------------------------------------------------------------
def test_pdf_text_from_every_page(qapp, tmp_path):
    path = make_pdf(tmp_path / "cv.PDF", ["Jane Doe", "Python developer"], ["Education"])
    lines = [x for x in doc.extract_text(path).splitlines() if x]
    assert lines == ["Jane Doe", "Python developer", "Education"]


def test_docx_paragraphs_lists_tables_and_text_boxes(tmp_path):
    item = "<w:pPr><w:tabs><w:tab/></w:tabs><w:numPr/></w:pPr>"
    box = (f"<w:p><mc:AlternateContent><mc:Choice>{para('In a box')}</mc:Choice>"
           f"<mc:Fallback>{para('In a box')}</mc:Fallback></mc:AlternateContent></w:p>")
    body = (para("Jane Doe") + para("Built APIs &amp; tools", item)
            + f"<w:tbl><w:tr><w:tc>{para('Acme')}</w:tc><w:tc>{para('2020–2024')}</w:tc></w:tr>"
              "</w:tbl>"
            + "<w:p><w:r><w:t>One</w:t><w:tab/><w:t>two</w:t><w:br/><w:t>three</w:t></w:r></w:p>"
            + box)
    path = make_docx(tmp_path / "cv.docx", body, part="word/document2.xml")
    assert doc.extract_text(path) == (
        "Jane Doe\n- Built APIs & tools\nAcme\n2020–2024\nOne\ttwo\nthree\n\nIn a box")


def test_files_that_cannot_be_read_say_why(qapp, tmp_path, monkeypatch, caplog):
    def file(name, data=b""):
        (tmp_path / name).write_bytes(data)
        return tmp_path / name

    assert problem(file("old.doc")) == doc.OLD_WORD
    assert problem(file("cv.txt", b"x")) == doc.UNSUPPORTED
    assert problem(tmp_path / "missing.pdf") == doc.DAMAGED
    for name in ("private-name.pdf", "private-name.docx"):
        assert problem(file(name, b"private text, not a document")) == doc.DAMAGED
    assert problem(file("locked.docx", doc.OLE_MAGIC + b"...")) == doc.PROTECTED
    assert problem(make_docx(tmp_path / "blank.docx", para("  "))) == doc.NO_TEXT
    good = make_pdf(tmp_path / "good.pdf", ["Jane"], ["Doe"])
    scan = PdfWriter()
    scan.add_blank_page(100, 100)
    scan.write(tmp_path / "scan.pdf")
    assert problem(tmp_path / "scan.pdf") == doc.NO_TEXT
    monkeypatch.setattr(doc, "MAX_PAGES", 1)
    assert problem(good) == doc.TOO_LONG
    monkeypatch.setattr(doc, "MAX_FILE_MB", 0)
    assert problem(good) == doc.TOO_LARGE
    assert "private" not in caplog.text  # neither names nor text are logged


def test_password_protected_pdf(qapp, tmp_path):
    source = PdfReader(make_pdf(tmp_path / "a.pdf", ["Jane"]))
    for name, password in (("locked.pdf", "secret"), ("no_editing.pdf", "")):
        writer = PdfWriter(clone_from=source)
        writer.encrypt(password, "owner", algorithm="RC4-128")
        writer.write(tmp_path / name)
    assert problem(tmp_path / "locked.pdf") == doc.PROTECTED
    assert doc.extract_text(tmp_path / "no_editing.pdf") == "Jane"  # opens without a password


def test_text_that_cannot_be_saved_is_cleaned():
    assert doc._tidy("a\0\ud800b  \n\n\n\nc\n") == "ab\n\nc"


def test_selftest_reads_both_kinds(qapp):
    assert selftest._check_documents()[0] == selftest.OK


# --- Settings → Prompts ---------------------------------------------------------------------
@pytest.fixture
def section(qtbot):
    sec = PromptSection()
    qtbot.addWidget(sec)
    sec.load(sm.Settings())
    sec.checks["resume"].setChecked(True)
    return sec


def choose(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path) if path else "", "")))


def test_upload_fills_the_resume_and_asks_before_replacing(section, tmp_path, monkeypatch):
    asked, reply = [], [QMessageBox.StandardButton.No]
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or reply[0]))
    editor = section.editors["resume"]
    choose(monkeypatch, make_docx(tmp_path / "a.docx", para("Jane Doe")))
    section.upload_btn.click()
    assert editor.toPlainText() == "Jane Doe" and not asked  # it was empty
    choose(monkeypatch, make_docx(tmp_path / "b.docx", para("John Doe")))
    section.upload_btn.click()
    assert editor.toPlainText() == "Jane Doe" and "Replace" in asked[0]
    reply[0] = QMessageBox.StandardButton.Yes
    section.upload_btn.click()
    assert editor.toPlainText() == "John Doe"
    s = sm.Settings()
    section.apply(s)
    assert s.llm.prompts == [sm.new_prompt("Default", resume="John Doe", use_resume=True)]


def test_a_cancelled_or_failed_upload_changes_nothing(section, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: warnings.append(a[2])))
    section.editors["resume"].setPlainText("Mine")
    choose(monkeypatch, None)
    section.upload_btn.click()
    assert not warnings
    (tmp_path / "cv.doc").write_bytes(b"x")
    choose(monkeypatch, tmp_path / "cv.doc")
    section.upload_btn.click()
    assert warnings == [doc.OLD_WORD]
    assert section.editors["resume"].toPlainText() == "Mine"
