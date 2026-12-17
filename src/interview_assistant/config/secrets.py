"""API key storage in Windows Credential Manager (via keyring): DeepSeek and Deepgram.

Keys never touch settings.json or the logs. All functions swallow backend errors and log
them, so a broken credential store shows up as "Configuration Required", not a crash.
"""

from __future__ import annotations

import logging

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

from .defaults import KEYRING_API_KEY_USER, KEYRING_DEEPGRAM_KEY_USER, KEYRING_SERVICE

log = logging.getLogger(__name__)


def _get(user: str) -> str | None:
    try:
        key = keyring.get_password(KEYRING_SERVICE, user)
    except KeyringError as e:
        log.error("credential store read failed: %s", e)
        return None
    return key or None


def _set(user: str, key: str) -> bool:
    key = key.strip()
    if not key:
        return _delete(user)
    try:
        keyring.set_password(KEYRING_SERVICE, user, key)
        return True
    except KeyringError as e:
        log.error("credential store write failed: %s", e)
        return False


def _delete(user: str) -> bool:
    try:
        keyring.delete_password(KEYRING_SERVICE, user)
    except PasswordDeleteError:
        pass  # nothing stored
    except KeyringError as e:
        log.error("credential store delete failed: %s", e)
        return False
    return True


# --- DeepSeek (answers) ------------------------------------------------------------------------
def get_api_key() -> str | None:
    return _get(KEYRING_API_KEY_USER)


def set_api_key(key: str) -> bool:
    """Store the key; an empty key removes it."""
    return _set(KEYRING_API_KEY_USER, key)


def delete_api_key() -> bool:
    return _delete(KEYRING_API_KEY_USER)


# --- Deepgram (cloud transcription) --------------------------------------------------------
def get_deepgram_key() -> str | None:
    return _get(KEYRING_DEEPGRAM_KEY_USER)


def set_deepgram_key(key: str) -> bool:
    """Store the key; an empty key removes it."""
    return _set(KEYRING_DEEPGRAM_KEY_USER, key)


def mask(key: str | None) -> str:
    """For display only: 'sk-1234…cdef'."""
    if not key:
        return ""
    return key if len(key) <= 10 else f"{key[:5]}…{key[-4:]}"
