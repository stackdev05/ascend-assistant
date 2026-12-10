"""Shared fixtures: isolated data folders and an in-memory keyring (never touches the real
Credential Manager or the user's settings)."""

from __future__ import annotations

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError


class MemoryKeyring(KeyringBackend):
    priority = 1  # type: ignore[assignment]

    def __init__(self) -> None:
        super().__init__()
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service, username):
        return self.store.get((service, username))

    def set_password(self, service, username, password):
        self.store[(service, username)] = password

    def delete_password(self, service, username):
        if self.store.pop((service, username), None) is None:
            raise PasswordDeleteError("not found")


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    previous = keyring.get_keyring()
    mem = MemoryKeyring()
    keyring.set_keyring(mem)
    yield mem
    keyring.set_keyring(previous)


@pytest.fixture
def memory_keyring(isolated_env) -> MemoryKeyring:
    return isolated_env


@pytest.fixture(autouse=True)
def no_save_prompt(monkeypatch):
    """Closing or clearing an App with a transcript asks "Save this interview?" in a modal
    box. Tests answer "Don't Save" unless they replace this themselves."""
    from interview_assistant.app import App

    answers: list[tuple[str, int]] = []

    def ask(self, reason, lines, span):
        answers.append((reason, lines))
        return "discard"

    monkeypatch.setattr(App, "_ask_save", ask)
    return answers
