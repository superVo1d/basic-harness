"""Opaque keys and encrypted MCP credentials."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet

from agent.security import (
    decrypt_mcp_token,
    encrypt_mcp_token,
    hash_api_key,
    key_prefix,
    new_api_key,
)


class SecurityTests(unittest.TestCase):
    def test_keys_are_opaque_and_hashed(self):
        key = new_api_key()
        self.assertTrue(key.startswith("sk_agent_"))
        self.assertEqual(key_prefix(key), key[:13])
        self.assertEqual(hash_api_key(key), hash_api_key(key))
        self.assertNotEqual(hash_api_key(key), key)

    def test_pepper_changes_the_hash(self):
        key = new_api_key()
        with patch.dict(os.environ, {"API_KEY_PEPPER": "one"}):
            first = hash_api_key(key)
        with patch.dict(os.environ, {"API_KEY_PEPPER": "two"}):
            second = hash_api_key(key)
        self.assertNotEqual(first, second)

    def test_mcp_token_round_trip(self):
        fernet_key = Fernet.generate_key().decode()
        with patch.dict(os.environ, {"MCP_TOKEN_KEY": fernet_key}):
            ciphertext = encrypt_mcp_token("secret-token")
            self.assertNotIn(b"secret-token", ciphertext)
            self.assertEqual(decrypt_mcp_token(ciphertext), "secret-token")


if __name__ == "__main__":
    unittest.main()
