import logging

from interview_assistant.config import secrets
from interview_assistant.config.defaults import KEYRING_API_KEY_USER, KEYRING_SERVICE
from interview_assistant.core.logging_setup import redact, setup_logging


def test_api_key_roundtrip(memory_keyring):
    assert secrets.get_api_key() is None
    assert secrets.set_api_key("  sk-abcdef1234567890  ")
    assert secrets.get_api_key() == "sk-abcdef1234567890"
    assert memory_keyring.store[(KEYRING_SERVICE, KEYRING_API_KEY_USER)] == "sk-abcdef1234567890"
    assert secrets.delete_api_key()
    assert secrets.get_api_key() is None
    assert secrets.delete_api_key()  # deleting twice is fine


def test_empty_key_deletes(memory_keyring):
    secrets.set_api_key("sk-abcdef1234567890")
    secrets.set_api_key("   ")
    assert secrets.get_api_key() is None


def test_mask():
    assert secrets.mask(None) == ""
    assert secrets.mask("sk-fake0000test1111") == "sk-fa…1111"


def test_redact():
    assert redact("auth failed for sk-fake0000test1111beef") == "auth failed for sk-***"
    assert redact("Authorization: Bearer abc.def") == "Authorization: Bearer ***"
    assert redact("nothing secret here") == "nothing secret here"


def test_log_file_never_contains_key(tmp_path):
    log_file = setup_logging(tmp_path / "logs")
    log = logging.getLogger("test.redact")
    log.error("request failed with key %s", "sk-fake0000test1111beef")
    try:
        raise RuntimeError("bad key sk-fake0000test1111beef")
    except RuntimeError:
        log.exception("boom")
    for h in logging.getLogger().handlers:
        h.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "sk-***" in text
    assert "fake0000" not in text
    for h in list(logging.getLogger().handlers):  # release the file for tmp cleanup
        h.close()
        logging.getLogger().removeHandler(h)
