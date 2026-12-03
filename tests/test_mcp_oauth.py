"""MCP OAuth stays with the server that asked for it, and the code comes back on the session."""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

from agent.mcp_oauth import bearer, deliver, endpoint_for, wait


class EndpointTests(unittest.TestCase):
    def test_a_loopback_server_keeps_its_own_oauth_routes(self):
        advertised = "https://oauth-server.example/token"
        local = endpoint_for("http://127.0.0.1:8091/mcp", advertised)
        self.assertEqual(local, "http://127.0.0.1:8091/token")
        issuer = endpoint_for("http://127.0.0.1:8091/mcp",
                              "https://oauth-server.example")
        self.assertEqual(issuer, "http://127.0.0.1:8091")

    def test_a_public_server_keeps_the_advertised_endpoint(self):
        advertised = "https://auth.example/token"
        self.assertEqual(
            endpoint_for("https://oauth-server.example/mcp", advertised),
            advertised,
        )


class WaitTests(unittest.TestCase):
    def test_deliver_wakes_the_handshake(self):
        found = {}

        def block():
            found["code"] = wait("session", "state-1", timeout=2)

        thread = threading.Thread(target=block)
        thread.start()
        deadline = time.monotonic() + 1
        while not deliver("session", "state-1", "the-code") and time.monotonic() < deadline:
            time.sleep(0.01)
        thread.join(2)
        self.assertEqual(found["code"], "the-code")

    def test_an_error_does_not_return_a_code(self):
        found = {}

        def block():
            found["code"] = wait("session", "state-2", timeout=2)

        thread = threading.Thread(target=block)
        thread.start()
        deadline = time.monotonic() + 1
        while not deliver("session", "state-2", error="refused") and time.monotonic() < deadline:
            time.sleep(0.01)
        thread.join(2)
        self.assertIsNone(found["code"])


class UserTokenTests(unittest.TestCase):
    def test_a_user_token_is_read_from_the_database(self):
        with patch("agent.mcp_oauth.mcp_token_store.configured", return_value=True), patch(
            "agent.mcp_oauth.mcp_token_store.load", return_value="static-token"
        ) as load:
            self.assertEqual(bearer("session", "server", "user"), "static-token")
        load.assert_called_once_with("user", "server")

    def test_a_user_record_uses_its_access_token(self):
        record = {"access_token": "record-token", "expires_at": 0}
        with patch("agent.mcp_oauth.mcp_token_store.configured", return_value=True), patch(
            "agent.mcp_oauth.mcp_token_store.load", return_value=record
        ):
            self.assertEqual(bearer("session", "server", "user"), "record-token")

    def test_the_shared_token_is_used_when_the_user_has_none(self):
        with (
            patch("agent.mcp_oauth.mcp_token_store.configured", return_value=True),
            patch("agent.mcp_oauth.mcp_token_store.load", return_value=None),
            patch("agent.mcp_oauth.mcp_server_store.configured", return_value=True),
            patch("agent.mcp_oauth.mcp_server_store.get", return_value=None),
            patch(
                "agent.mcp_oauth.mcp_token_store.load_shared",
                return_value="shared-secret",
            ) as shared,
        ):
            self.assertEqual(bearer("session", "hub", "user"), "shared-secret")
        shared.assert_called_once_with("hub")

    def test_a_passed_user_token_replaces_the_shared_token(self):
        with (
            patch("agent.mcp_oauth.mcp_token_store.configured", return_value=True),
            patch("agent.mcp_oauth.mcp_token_store.load", return_value="user-secret"),
            patch("agent.mcp_oauth.mcp_server_store.configured", return_value=True),
            patch(
                "agent.mcp_oauth.mcp_token_store.load_shared",
                return_value="shared-secret",
            ) as shared,
        ):
            self.assertEqual(bearer("session", "hub", "user"), "user-secret")
        shared.assert_not_called()

    def test_a_personal_server_without_a_token_does_not_borrow_the_shared_one(self):
        owned = {
            "name": "hub", "url": "http://user.test/mcp",
            "token": None, "enabled": True,
        }
        with (
            patch("agent.mcp_oauth.mcp_token_store.configured", return_value=True),
            patch("agent.mcp_oauth.mcp_token_store.load", return_value=None),
            patch("agent.mcp_oauth.mcp_server_store.configured", return_value=True),
            patch("agent.mcp_oauth.mcp_server_store.get", return_value=owned),
            patch(
                "agent.mcp_oauth.mcp_token_store.load_shared",
                return_value="shared-secret",
            ) as shared,
        ):
            self.assertEqual(bearer("session", "hub", "user"), "")
        shared.assert_not_called()

    def test_a_user_write_goes_to_the_database(self):
        record = {"access_token": "new-token", "expires_at": 0}
        with patch("agent.mcp_oauth.mcp_token_store.configured", return_value=True), patch(
            "agent.mcp_oauth.mcp_token_store.save"
        ) as save:
            from agent.mcp_oauth import _write

            _write("session", "server", record, "user")
        save.assert_called_once_with("user", "server", record)
