import sys

from interview_assistant import selftest
from interview_assistant.config import paths


def test_report_passes_with_warnings_and_fails_on_failure(tmp_path, monkeypatch):
    report = tmp_path / "r.txt"
    monkeypatch.setattr(selftest, "CHECKS", [
        ("a", lambda: (selftest.OK, "fine")),
        ("b", lambda: (selftest.WARN, "model not downloaded yet")),
    ])
    assert selftest.run(report) == 0
    text = report.read_text(encoding="utf-8")
    assert "[warn] b" in text and text.strip().endswith("RESULT: PASS")

    def boom():
        raise RuntimeError("DLL load failed")

    monkeypatch.setattr(selftest, "CHECKS", [("a", lambda: (selftest.OK, "fine")),
                                             ("c", boom)])
    assert selftest.run(report) == 1
    text = report.read_text(encoding="utf-8")
    assert "[FAIL] c" in text and "DLL load failed" in text and "RESULT: FAIL" in text


def test_qt_check_builds_the_ui_offscreen(qapp):
    status, detail = selftest._check_qt()
    assert status == selftest.OK, detail
    assert "settings panel" in detail


def test_bundled_models_folder_is_used_only_by_the_frozen_exe(tmp_path, monkeypatch):
    exe = tmp_path / "InterviewAssistant.exe"
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(sys, "executable", str(exe))
    assert paths.models_dir() != tmp_path / "models"  # running from source
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert paths.models_dir() == tmp_path / "models"
    (tmp_path / "models").rmdir()
    assert paths.models_dir() == paths.local_dir() / "models"
