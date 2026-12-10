"""Saved interviews: the library index and Settings → Interviews (open, rename, delete)."""

import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PySide6.QtWidgets import QInputDialog, QMessageBox

from interview_assistant.config import settings as sm
from interview_assistant.core.library import InterviewLibrary, LibraryError
from interview_assistant.core.transcript import Segment
from interview_assistant.ui import interview_viewer
from interview_assistant.ui.settings_panel import InterviewsSection, SettingsPanel

T0 = datetime(2026, 12, 10, 9, 30)


def segs(start=T0, minutes=42):
    return [Segment("loopback", start, "Tell me about yourself."),
            Segment("mic", start + timedelta(minutes=minutes), "Thanks!")]


def saved(folder: Path, name: str, lib: InterviewLibrary, start=T0) -> Path:
    path = folder / f"{name}.md"
    path.write_text("## Overview\nA backend interview.\n\n## Transcript\n", encoding="utf-8")
    lib.add(path, segs(start))
    return path


# --- library ---------------------------------------------------------------------------------
def test_add_updates_instead_of_duplicating_and_lists_newest_first(tmp_path):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    a = saved(tmp_path, "older", lib, T0 - timedelta(days=3))
    saved(tmp_path, "newer", lib)
    lib.add(Path(str(a).upper()), segs(T0 - timedelta(days=3), 10))  # same file, other case
    again = InterviewLibrary(tmp_path / "interviews.json")  # reloaded from disk
    names = [e.name for e in again.entries()]
    assert names == ["newer", "older"]
    older = again.get(a)
    assert older.minutes == 10 and older.lines == 2 and older.exists
    text = (tmp_path / "interviews.json").read_text(encoding="utf-8")
    assert "Tell me about yourself" not in text  # metadata only


def test_missing_file_is_flagged_and_can_be_forgotten(tmp_path):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    p = saved(tmp_path, "gone", lib)
    p.unlink()
    assert not lib.get(p).exists
    lib.forget(p)
    assert lib.entries() == []


def test_rename_cleans_the_name_and_keeps_md(tmp_path):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    p = saved(tmp_path, "Interview 2026-12-10 0930", lib)
    new = lib.rename(p, "Acme: backend round?")
    assert new == tmp_path / "Acme backend round.md" and new.is_file() and not p.exists()
    assert lib.get(new) is not None and lib.get(p) is None
    assert lib.rename(new, "acme backend round").name == "acme backend round.md"  # case only


def test_rename_refuses_clashes_empty_names_and_locked_files(tmp_path, monkeypatch):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    a = saved(tmp_path, "a", lib)
    saved(tmp_path, "b", lib)
    with pytest.raises(LibraryError, match="already exists"):
        lib.rename(a, "b")
    with pytest.raises(LibraryError, match="enter a name"):
        lib.rename(a, "  ")
    with pytest.raises(LibraryError, match="enter a name"):
        lib.rename(a, "???")

    def locked(self, target):
        raise PermissionError(32, "in use")

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(LibraryError, match="open in another program"):
        lib.rename(a, "c")
    assert a.is_file()


def test_delete_removes_file_and_entry(tmp_path):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    p = saved(tmp_path, "x", lib)
    lib.delete(p)
    assert not p.exists() and lib.entries() == []


def test_corrupt_index_is_set_aside(tmp_path):
    index = tmp_path / "interviews.json"
    index.write_text("{oops", encoding="utf-8")
    assert InterviewLibrary(index).entries() == []
    assert list(tmp_path.glob("interviews.json.bad-*"))
    index.write_text('{"interviews": [{"path": "x.md"}, {"path": "y.md", "started": "bad"}]}',
                     encoding="utf-8")
    assert InterviewLibrary(index).entries() == []  # incomplete entries are skipped


# --- the Interviews page -----------------------------------------------------------------------
def page(qtbot, lib) -> InterviewsSection:
    panel = SettingsPanel(sm.Settings(), library=lib)
    qtbot.addWidget(panel)
    panel.show_section("Interviews")
    sec = panel.current_section
    assert isinstance(sec, InterviewsSection)
    return sec


def test_page_lists_interviews_and_greys_missing_ones(qtbot, tmp_path):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    saved(tmp_path, "first", lib, T0 - timedelta(days=30))  # sorts by date, not by text
    gone = saved(tmp_path, "second", lib, T0 - timedelta(days=1))
    saved(tmp_path, "third", lib)
    gone.unlink()
    sec = page(qtbot, lib)
    rows = [[sec.tree.topLevelItem(i).text(c) for c in range(3)]
            for i in range(sec.tree.topLevelItemCount())]
    assert rows[0] == ["third", "10 Dec 2026, 09:30", "42 min"]
    assert rows[1][0] == "second (missing)" and rows[2][0] == "first"
    assert not sec.open_btn.isEnabled() and not sec.delete_btn.isEnabled()  # nothing selected
    sec.tree.setCurrentItem(sec.tree.topLevelItem(1))
    assert not sec.open_btn.isEnabled() and not sec.rename_btn.isEnabled()
    assert sec.delete_btn.text() == "Remove from list" and sec.delete_btn.isEnabled()
    sec.delete_btn.click()  # missing: just forgotten, no question
    assert sec.tree.topLevelItemCount() == 2
    assert not sec.empty_lbl.isVisible()


def test_rename_from_the_page(qtbot, tmp_path, monkeypatch):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    p = saved(tmp_path, "Interview 2026-12-10 0930", lib)
    sec = page(qtbot, lib)
    sec.tree.setCurrentItem(sec.tree.topLevelItem(0))
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("Acme final round", True)))
    sec.rename_btn.click()
    assert (tmp_path / "Acme final round.md").is_file() and not p.exists()
    assert sec.tree.topLevelItem(0).text(0) == "Acme final round"
    assert sec.selected().name == "Acme final round"  # stays selected
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: warnings.append(a[2])))
    saved(tmp_path, "other", lib)
    sec.refresh()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("other", True)))
    sec.tree.setCurrentItem(next(sec.tree.topLevelItem(i) for i in range(2)
                                 if sec.tree.topLevelItem(i).text(0) == "Acme final round"))
    sec.rename_btn.click()
    assert warnings and "already exists" in warnings[0]


def test_delete_from_the_page_asks_first(qtbot, tmp_path, monkeypatch):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    p = saved(tmp_path, "x", lib)
    sec = page(qtbot, lib)
    sec.tree.setCurrentItem(sec.tree.topLevelItem(0))
    asked = []

    def answer(choice):
        def question(parent, title, text, *rest):
            asked.append(text)
            return choice
        return staticmethod(question)

    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.No))
    sec.delete_btn.click()
    assert p.exists() and "permanently" in asked[0]
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.Yes))
    sec.delete_btn.click()
    assert not p.exists() and sec.tree.topLevelItemCount() == 0
    assert sec.empty_lbl.isVisible() if sec.isVisible() else "No saved interviews yet" in \
        sec.empty_lbl.text()


def test_open_shows_the_interview_rendered(qtbot, tmp_path, monkeypatch):
    lib = InterviewLibrary(tmp_path / "interviews.json")
    saved(tmp_path, "x", lib)
    sec = page(qtbot, lib)
    shown = []
    monkeypatch.setattr(interview_viewer.InterviewViewer, "exec",
                        lambda self: shown.append(self) or 0)
    sec.tree.setCurrentItem(sec.tree.topLevelItem(0))
    sec.open_btn.click()
    viewer = shown[0]
    qtbot.addWidget(viewer)
    assert "A backend interview." in viewer.browser.toPlainText()
    assert viewer.windowTitle() == "x" and viewer.open_btn.isEnabled()


def test_viewer_explains_files_it_cannot_show(qtbot, tmp_path, monkeypatch):
    big = tmp_path / "big.md"
    big.write_text("x", encoding="utf-8")
    monkeypatch.setattr(interview_viewer, "MAX_VIEW_BYTES", 0)
    v = interview_viewer.InterviewViewer(big)
    qtbot.addWidget(v)
    assert "too large" in v.message.text() and v.browser.isHidden()
    gone = interview_viewer.InterviewViewer(tmp_path / "none.md")
    qtbot.addWidget(gone)
    assert "missing" in gone.message.text() and not gone.open_btn.isEnabled()


def test_empty_page_names_the_save_hotkey(qtbot, tmp_path):
    sec = page(qtbot, InterviewLibrary(tmp_path / "interviews.json"))
    assert sec.empty_lbl.text() == ("No saved interviews yet. Use Save (Ctrl+Shift+D) or save "
                                    "when closing.")


def test_saving_adds_to_the_library(qtbot, qapp, tmp_path, monkeypatch):
    from tests.fakes import FakeSdk
    from tests.unit.test_usage_and_saving import summary_app

    app = summary_app(qapp, tmp_path, FakeSdk(), monkeypatch)
    qtbot.addWidget(app.window)
    app.window.save_btn.click()
    entries = app.library.entries()
    assert len(entries) == 1
    assert os.path.normcase(entries[0].path) == os.path.normcase(str(app.target.resolve()))
    assert entries[0].lines == 4 and entries[0].minutes == 42
