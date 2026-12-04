"""Client attachments land in the session workspace as @file: references."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import FormData
from PIL import Image
from aiohttp.test_utils import TestClient, TestServer

from agent import attachments
from agent.app import create_app


def _form(name: str, payload: bytes, content_type: str = "text/plain") -> FormData:
    form = FormData(quote_fields=False)
    form.add_field("files", payload, filename=name, content_type=content_type)
    return form


class AttachmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self._home = patch("agent.workspace.BASE_PATH", Path(self._dir.name))
        self._home.start()
        self.addCleanup(self._home.stop)
        self.client = TestClient(TestServer(create_app()))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def _stored(self, session_id: str, name: str) -> Path:
        return Path(self._dir.name) / "data" / "workspaces" / session_id / "attachments" / name

    async def test_upload_returns_a_ref_and_writes_the_file(self):
        resp = await self.client.post(
            "/api/v1/sessions/task1/attachments", data=_form("brief.txt", b"hello"),
        )
        body = await resp.json()
        self.assertEqual(resp.status, 200)
        self.assertEqual(body["refs"], ["@file:attachments/brief.txt"])
        self.assertEqual(body["attachments"][0]["bytes"], 5)
        self.assertEqual(body["attachments"][0]["media_type"], "text/plain")
        self.assertEqual(self._stored("task1", "brief.txt").read_bytes(), b"hello")

    async def test_names_are_sanitized_and_collisions_bumped(self):
        first = await self.client.post(
            "/api/v1/sessions/s1/attachments", data=_form("../../evil name.txt", b"a"),
        )
        second = await self.client.post(
            "/api/v1/sessions/s1/attachments", data=_form("../../evil name.txt", b"b"),
        )
        self.assertEqual((await first.json())["refs"], ["@file:attachments/evil-name.txt"])
        self.assertEqual((await second.json())["refs"], ["@file:attachments/evil-name-2.txt"])
        self.assertEqual(self._stored("s1", "evil-name.txt").read_bytes(), b"a")
        self.assertEqual(self._stored("s1", "evil-name-2.txt").read_bytes(), b"b")

    async def test_cyrillic_letters_stay_in_the_stored_name(self):
        resp = await self.client.post(
            "/api/v1/sessions/s1/attachments",
            data=_form("билет 1299.png", b"img", content_type="image/png"),
        )
        body = await resp.json()
        self.assertEqual(resp.status, 200)
        self.assertEqual(body["refs"], ["@file:attachments/билет-1299.png"])
        self.assertEqual(self._stored("s1", "билет-1299.png").read_bytes(), b"img")

    async def test_bad_session_id_is_rejected(self):
        resp = await self.client.post(
            "/api/v1/sessions/bad.id/attachments", data=_form("a.txt", b"x"),
        )
        self.assertEqual(resp.status, 400)

    async def test_oversized_file_is_refused_and_not_left_behind(self):
        with patch.object(attachments.settings, "attachment_max_bytes", 4):
            resp = await self.client.post(
                "/api/v1/sessions/big/attachments", data=_form("a.txt", b"12345"),
            )
        self.assertEqual(resp.status, 413)
        self.assertFalse(self._stored("big", "a.txt").exists())

    async def test_bearer_token_is_required_when_configured(self):
        with patch.object(attachments.settings, "api_token", "secret"):
            denied = await self.client.post(
                "/api/v1/sessions/auth/attachments", data=_form("a.txt", b"x"),
            )
            allowed = await self.client.post(
                "/api/v1/sessions/auth/attachments", data=_form("a.txt", b"x"),
                headers={"Authorization": "Bearer secret"},
            )
        self.assertEqual(denied.status, 401)
        self.assertEqual(allowed.status, 200)

    async def test_image_thumb_is_a_small_jpeg_and_a_stray_name_is_missing(self):
        buffer = BytesIO()
        Image.new("RGB", (400, 200), (10, 20, 30)).save(buffer, format="PNG")
        uploaded = await self.client.post(
            "/api/v1/sessions/pics/attachments",
            data=_form("palm.png", buffer.getvalue(), content_type="image/png"),
        )
        self.assertEqual(uploaded.status, 200)
        thumb = await self.client.get(
            "/api/v1/sessions/pics/attachments/palm.png?thumb=1",
        )
        body = await thumb.read()
        self.assertEqual(thumb.status, 200)
        self.assertEqual(thumb.headers["Content-Type"], "image/jpeg")
        self.assertTrue(body.startswith(b"\xff\xd8"))
        with Image.open(BytesIO(body)) as image:
            self.assertLessEqual(max(image.size), 256)
        original = await self.client.get("/api/v1/sessions/pics/attachments/palm.png")
        self.assertEqual(original.headers["Content-Type"], "image/png")
        missing = await self.client.get("/api/v1/sessions/pics/attachments/..")
        self.assertEqual(missing.status, 404)
        hidden = await self.client.get("/api/v1/sessions/pics/attachments/.thumbs")
        self.assertEqual(hidden.status, 404)


class WorkspaceCleanupTests(unittest.TestCase):
    def test_delete_session_removes_the_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("agent.session.SESSIONS_PATH", Path(tmp) / "sessions"), \
                    patch("agent.workspace.BASE_PATH", Path(tmp)):
                from agent.session import Session, delete_session

                session = Session(_id="wipe")
                session.add({"role": "user", "content": "hi"})
                session.write()
                leftover = Path(tmp) / "data" / "workspaces" / \
                    "wipe" / "attachments" / "keep.txt"
                leftover.parent.mkdir(parents=True)
                leftover.write_text("x", encoding="utf-8")
                thumb = Path(tmp) / "data" / "attachment-thumbs" / "wipe" / "keep.txt.jpg"
                thumb.parent.mkdir(parents=True)
                thumb.write_bytes(b"jpeg")

                self.assertTrue(delete_session("wipe"))
                self.assertFalse(leftover.exists())
                self.assertFalse(thumb.exists())
