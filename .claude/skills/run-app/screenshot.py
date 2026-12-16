"""Screenshots of Interview Assistant with sample data: no audio, models, API key or network.

    python .claude/skills/run-app/screenshot.py OUT_DIR [targets...] [--size WxH]

Targets: main, compact, settings (every page), settings:<Page title>.
The default is: main compact settings.

It uses a throwaway data folder and an empty keyring, so the developer's real settings, usage
log, interview list and API key are never read or written.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
_tmp = tempfile.mkdtemp(prefix="ia-shots-")
os.environ["APPDATA"] = os.path.join(_tmp, "roaming")
os.environ["LOCALAPPDATA"] = os.path.join(_tmp, "local")

import keyring  # noqa: E402
from keyring.backends import null  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

keyring.set_keyring(null.Keyring())  # no key -> no balance request, nothing from the vault

from interview_assistant.config import settings as sm  # noqa: E402
from interview_assistant.ui.main_window import MainWindow  # noqa: E402
from interview_assistant.ui.settings_panel import SettingsPanel  # noqa: E402
from interview_assistant.ui.theme import apply_theme  # noqa: E402

SAMPLE_LINES = [
    ("loopback", 0, "Thanks for joining. Could you walk me through a project you're proud of?"),
    ("mic", 7, "Sure. Last year I rebuilt our payments ledger on an event pipeline."),
    ("loopback", 16, "How did you make sure the migration didn't lose any data?"),
]
SAMPLE_ANSWER = (
    "**Dual-write, then reconcile.**\n\n"
    "- Wrote every payment to both ledgers for two weeks\n"
    "- A nightly job compared balances per account and flagged any drift\n"
    "- Switched reads over only after 14 clean nights; zero lost entries\n"
)


def settle(app: QApplication, rounds: int = 8) -> None:
    for _ in range(rounds):
        app.processEvents()


def save(widget: QWidget, out: Path, name: str) -> None:
    path = out / f"{name}.png"
    widget.grab().save(str(path))
    print(path)


def sample_window(size: tuple[int, int] | None) -> MainWindow:
    w = MainWindow()
    t0 = datetime.now().replace(microsecond=0)
    for source, seconds, text in SAMPLE_LINES:
        w.transcript.append_segment(source, t0 + timedelta(seconds=seconds), text)
    w.answer.begin()
    w.answer.append_delta(SAMPLE_ANSWER)
    w.answer.finish()
    w.resize(*(size or (520, 640)))
    return w


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("targets", nargs="*", default=["main", "compact", "settings"])
    ap.add_argument("--size", help="window/panel size, e.g. 760x500")
    args = ap.parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    args.out.mkdir(parents=True, exist_ok=True)

    app = QApplication([])
    apply_theme(app)
    for target in args.targets:
        if target in ("main", "compact"):
            w = sample_window(size)
            w.show()
            settle(app)
            if target == "compact":
                w.set_window_mode(True, 0.9, True)
                if size:
                    w.resize(*size)
                else:
                    w.place_compact_default()  # the size the app gives a first compact window
                settle(app)
            save(w, args.out, target)
            w.close()
        elif target == "settings" or target.startswith("settings:"):
            panel = SettingsPanel(sm.Settings())
            titles = [s.title for s in panel.sections]
            wanted = titles if target == "settings" else [target.split(":", 1)[1]]
            unknown = [t for t in wanted if t not in titles]
            if unknown:
                print(f"unknown page {unknown}; pages: {titles}", file=sys.stderr)
                return 2
            panel.show()
            panel.resize(*(size or (880, 600)))
            for title in wanted:
                panel.show_section(title)
                settle(app)
                save(panel, args.out, f"settings_{slug(title)}")
            panel.close()
        else:
            print(f"unknown target {target!r}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
