"""Opaque API keys and encrypted MCP credentials.

API keys are never stored in clear text. They are random, prefixed for
readability, and hashed with HMAC-SHA256 using ``API_KEY_PEPPER``. MCP tokens
are encrypted with Fernet using ``MCP_TOKEN_KEY`` and are never returned by an
endpoint.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

from cryptography.fernet import Fernet, InvalidToken

from agent.config import Settings


KEY_PREFIX = "sk_agent_"


def new_api_key() -> str:
    """A fresh opaque key. The caller stores only its hash."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def key_prefix(key: str) -> str:
    """A short, non-secret hint shown in key lists."""
    return key[: len(KEY_PREFIX) + 4]


def hash_api_key(key: str) -> str:
    settings = Settings()
    pepper = settings.api_key_pepper.encode("utf-8")
    return hmac.new(pepper, key.encode("utf-8"), hashlib.sha256).hexdigest()


def _fernet() -> Fernet:
    key = Settings().mcp_token_key
    if not key:
        raise RuntimeError("MCP_TOKEN_KEY is not configured")
    try:
        return Fernet(key.encode("utf-8"))
    except (ValueError, TypeError) as exc:
        raise RuntimeError("MCP_TOKEN_KEY is not a valid Fernet key") from exc


def encrypt_mcp_token(token: str) -> bytes:
    return _fernet().encrypt(token.encode("utf-8"))


def decrypt_mcp_token(ciphertext: bytes) -> str:
    try:
        return _fernet().decrypt(ciphertext).decode("utf-8")
    except InvalidToken as exc:
        raise RuntimeError("MCP token could not be decrypted") from exc
