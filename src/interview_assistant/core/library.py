"""The list of interviews the app has saved, for Settings → Interviews.

The index stores only where each file is and when/how long the interview was; the
transcript and summary live only in the user's own file. Renaming and deleting act on that
file. Paths are compared case-insensitively, as Windows does.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .export import clean_name, write_text_atomic
from .transcript import Segment

log = logging.getLogger(__name__)


class LibraryError(Exception):
    """A rename/delete that couldn't be done; the message is shown to the user."""


@dataclass
class Entry:
    path: str
    saved_at: str  # ISO time of the last save
    started: str  # ISO time of the first transcript line
    minutes: int
    lines: int

    @property
    def file(self) -> Path:
        return Path(self.path)

    @property
    def name(self) -> str:
        return self.file.stem

    @property
    def exists(self) -> bool:
        return self.file.is_file()

    @property
    def started_at(self) -> datetime:
        return datetime.fromisoformat(self.started)


def _key(path: Path | str) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


class InterviewLibrary:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, Entry] = self._load()

    # --- queries ---------------------------------------------------------------------------
    def entries(self) -> list[Entry]:
        """Newest first."""
        with self._lock:
            return sorted(self._entries.values(), key=lambda e: e.started, reverse=True)

    def get(self, path: Path | str) -> Entry | None:
        with self._lock:
            return self._entries.get(_key(path))

    # --- changes ---------------------------------------------------------------------------
    def add(self, path: Path, segments: list[Segment]) -> Entry:
        """Record a saved file (saving to the same file again updates its entry)."""
        started, ended = segments[0].started_at, segments[-1].started_at
        entry = Entry(path=str(Path(path).resolve()), saved_at=datetime.now().isoformat(
            timespec="seconds"), started=started.isoformat(timespec="seconds"),
            minutes=max(1, round((ended - started).total_seconds() / 60)),
            lines=len(segments))
        with self._lock:
            self._entries[_key(path)] = entry
            self._save()
        return entry

    def rename(self, path: Path | str, new_name: str) -> Path:
        """Rename the file in its folder (.md kept). Raises LibraryError with the reason."""
        old = Path(path)
        name = clean_name(new_name)
        if not name or not name.removesuffix(".md").strip():
            raise LibraryError("Please enter a name (\\ / : * ? \" < > | aren't allowed).")
        if not name.lower().endswith(".md"):
            name += ".md"
        new = old.with_name(name)
        if new.name == old.name:
            return old
        if new.exists() and _key(new) != _key(old):  # a case-only change is the same file
            raise LibraryError(f"“{new.stem}” already exists in that folder.")
        try:
            old.rename(new)
        except FileNotFoundError as e:
            raise LibraryError("The file is missing: it was moved or deleted outside the "
                               "app.") from e
        except PermissionError as e:
            raise LibraryError("The file is open in another program. Close it and try "
                               "again.") from e
        except OSError as e:
            raise LibraryError(f"Couldn't rename the file: {e.strerror or e}") from e
        with self._lock:
            entry = self._entries.pop(_key(old), None)
            if entry is not None:
                entry.path = str(new)
                self._entries[_key(new)] = entry
                self._save()
        log.info("library: renamed an interview")
        return new

    def delete(self, path: Path | str) -> None:
        """Delete the file permanently and forget it."""
        file = Path(path)
        try:
            file.unlink(missing_ok=True)
        except PermissionError as e:
            raise LibraryError("The file is open in another program. Close it and try "
                               "again.") from e
        except OSError as e:
            raise LibraryError(f"Couldn't delete the file: {e.strerror or e}") from e
        self._forget(file)
        log.info("library: deleted an interview")

    def forget(self, path: Path | str) -> None:
        """Remove from the list only (for files already gone)."""
        self._forget(Path(path))
        log.info("library: forgot an interview")

    def _forget(self, path: Path) -> None:
        with self._lock:
            if self._entries.pop(_key(path), None) is not None:
                self._save()

    # --- storage ---------------------------------------------------------------------------
    def _load(self) -> dict[str, Entry]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            bad = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
            log.warning("library: unreadable index (%s), starting a new one",
                        type(e).__name__)
            try:
                os.replace(self.path, bad)
            except OSError:
                pass
            return {}
        entries: dict[str, Entry] = {}
        for item in raw.get("interviews", []) if isinstance(raw, dict) else []:
            try:
                entry = Entry(path=str(item["path"]), saved_at=str(item.get("saved_at", "")),
                              started=str(item["started"]), minutes=int(item.get("minutes", 0)),
                              lines=int(item.get("lines", 0)))
                entry.started_at  # noqa: B018 - validates the date
            except (KeyError, TypeError, ValueError):
                continue
            entries[_key(entry.path)] = entry
        return entries

    def _save(self) -> None:
        data = {"version": 1, "interviews": [asdict(e) for e in self._entries.values()]}
        try:
            write_text_atomic(self.path, json.dumps(data, indent=1, ensure_ascii=False))
        except OSError as e:
            log.warning("library: could not save the index (%s)", type(e).__name__)
