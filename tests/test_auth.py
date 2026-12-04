"""Bearer authentication middleware in multi-user mode."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.auth import authenticate
from agent.domain.models import User


class AuthTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = web.Application(middlewares=[authenticate])
        app.router.add_get("/health", lambda request: web.json_response({"ok": True}))
        app.router.add_get("/private", lambda request: web.json_response({"ok": True}))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def test_health_is_public(self):
        with patch("agent.db.configured", return_value=True):
            response = await self.client.get("/health")
        self.assertEqual(response.status, 200)

    async def test_artifact_links_skip_the_api_key(self):
        with patch("agent.db.configured", return_value=True):
            response = await self.client.get("/artifacts/sess/ab/file.png")
        self.assertEqual(response.status, 404)

    async def test_missing_key_is_rejected(self):
        with patch("agent.db.configured", return_value=True):
            response = await self.client.get("/private")
        self.assertEqual(response.status, 401)

    async def test_valid_key_is_accepted(self):
        user = User(id="u1", login="alice")

        async def accept(key):
            return user if key == "good" else None

        with patch("agent.db.configured", return_value=True), patch(
            "agent.repos.users.authenticate", accept
        ):
            response = await self.client.get(
                "/private", headers={"Authorization": "Bearer good"}
            )
        self.assertEqual(response.status, 200)


if __name__ == "__main__":
    unittest.main()
