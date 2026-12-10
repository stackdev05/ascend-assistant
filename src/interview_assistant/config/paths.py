"""Per-user data locations.

Roaming  (%APPDATA%\\InterviewAssistant):       settings.json (small, user preferences)
Local    (%LOCALAPPDATA%\\InterviewAssistant):  models/ (Whisper cache), logs/
"""

from __future__ import annotations

import os
from pathlib import Path

from .defaults import APP_NAME


def _base(env_var: str) -> Path:
    root = os.environ.get(env_var) or str(Path.home())
    return Path(root) / APP_NAME


def config_dir() -> Path:
    return _base("APPDATA")


def local_dir() -> Path:
    return _base("LOCALAPPDATA")


def settings_file() -> Path:
    return config_dir() / "settings.json"


def models_dir() -> Path:
    return local_dir() / "models"


def logs_dir() -> Path:
    return local_dir() / "logs"
