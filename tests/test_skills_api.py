"""Skill CRUD routes. Handlers are called directly; no network."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from agent.app import create_app
from agent.routes import skills as routes
from agent.session import Session


_DOC = """---
name: alpha
description: A private skill.
---

# Steps
Say hello.
"""


class _Request:
    def __init__(self, *, method="GET", query=None, match_info=None, payload=None, user=None):
        self.method = method
        self.query = query or {}
        self.match_info = match_info or {}
        self._payload = payload
        self._user = user
        self.headers = {}
        self.content_length = (
            len(json.dumps(payload).encode("utf-8")) if payload is not None else None
        )

    def get(self, key, default=None):
        if key == "user":
            return self._user
        return default

    async def json(self):
        return self._payload


class SkillRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        root = Path(self._dir.name)
        self.shared = root / "shared"
        self.user = root / "user"
        self.sessions = root / "sessions"
        self.users = root / "users"
        for path in (self.shared, self.user, self.sessions, self.users):
            path.mkdir()
        self._patches = [
            patch("agent.skills.SHARED_ROOT", self.shared),
            patch("agent.skills.USER_ROOT", self.user),
            patch("agent.skills.SESSION_SKILLS", self.sessions),
            patch("agent.skills.USERS_ROOT", self.users),
            patch("agent.session.SESSIONS_PATH", self.sessions),
            patch("agent.session._db_mode", return_value=False),
        ]
        for item in self._patches:
            item.start()
            self.addCleanup(item.stop)
        self.alice = types.SimpleNamespace(id="alice")
        self.bob = types.SimpleNamespace(id="bob")

    async def test_user_skill_is_private_and_manageable(self):
        created = await routes.handle_create_skill(
            _Request(
                method="POST",
                payload={"name": "alpha", "content": _DOC},
                user=self.alice,
            )
        )
        self.assertEqual(created.status, 201)
        self.assertEqual(json.loads(created.body)["name"], "alpha")
        self.assertTrue(
            (self.users / "alice" / "skills" / "alpha" / "SKILL.md").is_file()
        )

        listed = await routes.handle_list_skills(_Request(user=self.alice))
        self.assertEqual(
            [row["name"] for row in json.loads(listed.body)["data"]], ["alpha"]
        )

        patched = await routes.handle_patch_skill(
            _Request(
                method="PATCH",
                match_info={"name": "alpha"},
                payload={"content": _DOC.replace("private", "updated")},
                user=self.alice,
            )
        )
        self.assertEqual(patched.status, 200)
        viewed = await routes.handle_get_skill(
            _Request(match_info={"name": "alpha"}, user=self.alice)
        )
        self.assertEqual(viewed.status, 200)
        self.assertIn("updated", json.loads(viewed.body)["content"])

        bob_list = await routes.handle_list_skills(_Request(user=self.bob))
        self.assertEqual(json.loads(bob_list.body)["data"], [])

        bob_read = await routes.handle_get_skill(
            _Request(match_info={"name": "alpha"}, user=self.bob)
        )
        self.assertEqual(bob_read.status, 404)

        removed = await routes.handle_delete_skill(
            _Request(method="DELETE", match_info={"name": "alpha"}, user=self.alice)
        )
        self.assertEqual(removed.status, 200)
        self.assertFalse((self.users / "alice" / "skills" / "alpha").exists())

    async def test_route_is_registered(self):
        client = TestClient(TestServer(create_app()))
        await client.start_server()
        try:
            response = await client.get("/api/v1/skills")
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["object"], "list")
        finally:
            await client.close()

    async def test_session_skill_is_visible_only_in_that_session(self):
        session = Session(_id="s1", user_id="alice")
        await session.save()

        created = await routes.handle_create_skill(
            _Request(
                method="POST",
                payload={
                    "name": "local",
                    "content": _DOC.replace("name: alpha", "name: local"),
                    "scope": "session",
                    "session_id": "s1",
                },
                user=self.alice,
            )
        )
        self.assertEqual(created.status, 201)
        self.assertTrue(
            (
                self.users
                / "alice"
                / "session_skills"
                / "s1"
                / "local"
                / "SKILL.md"
            ).is_file()
        )

        listed = await routes.handle_list_skills(
            _Request(query={"session_id": "s1"}, user=self.alice)
        )
        self.assertIn("local", [row["name"] for row in json.loads(listed.body)["data"]])

        without = await routes.handle_list_skills(_Request(user=self.alice))
        self.assertNotIn("local", [row["name"]
                         for row in json.loads(without.body)["data"]])
