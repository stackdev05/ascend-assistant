"""DeepSeek API key storage in Windows Credential Manager (via keyring).

The key never touches settings.json or the logs. All functions swallow backend errors and
log them, so a broken credential store shows up as "Configuration Required", not a crash.
"""

from __future__ import annotations

import logging

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

from .defaults import KEYRING_API_KEY_USER, KEYRING_SERVICE

log = logging.getLogger(__name__)


def get_api_key() -> str | None:
    try:
        key = keyring.get_password(KEYRING_SERVICE, KEYRING_API_KEY_USER)
    except KeyringError as e:
        log.error("credential store read failed: %s", e)
        return None
    return key or None


def set_api_key(key: str) -> bool:
    key = key.strip()
    if not key:
        return delete_api_key()
    try:
        keyring.set_password(KEYRING_SERVICE, KEYRING_API_KEY_USER, key)
        return True
    except KeyringError as e:
        log.error("credential store write failed: %s", e)
        return False


def delete_api_key() -> bool:
    try:
        keyring.delete_password(KEYRING_SERVICE, KEYRING_API_KEY_USER)
    except PasswordDeleteError:
        pass  # nothing stored
    except KeyringError as e:
        log.error("credential store delete failed: %s", e)
        return False
    return True


def mask(key: str | None) -> str:
    """For display only: 'sk-1234…cdef'."""
    if not key:
        return ""
    return key if len(key) <= 10 else f"{key[:5]}…{key[-4:]}"
