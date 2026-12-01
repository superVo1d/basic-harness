"""Session lineage: parent/child metadata and cleanup."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agent.session import (
    Session,
    delete_session,
    latest_session_id,
    list_sessions,
)
from agent.repos.sessions import _message, latest


class DatabaseLatestSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_latest_is_scoped_to_user_and_excludes_children_by_default(self):
        for include_children, result in ((False, {"id": "parent"}),
                                         (True, {"id": "child"}),
                                         (False, None)):
            with self.subTest(include_children=include_children, result=result):
                cursor = MagicMock()
                cursor.fetchone = AsyncMock(return_value=result)
                conn = MagicMock()
                conn.execute = AsyncMock(return_value=cursor)
                with patch("agent.repos.sessions.connection") as connection:
                    connection.return_value.__aenter__.return_value = conn
                    actual = await latest("user-1", include_children=include_children)
                self.assertEqual(actual, result["id"] if result else None)
                sql, params = conn.execute.call_args.args
                self.assertIn("WHERE user_id = %s", sql)
                self.assertEqual(params, ("user-1",))
                if include_children:
                    self.assertNotIn("parent_id IS NULL", sql)
                else:
                    self.assertIn("role = 'main' AND parent_id IS NULL", sql)


class SessionLineageTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.sessions = Path(self._dir.name) / "sessions"
        self.sessions.mkdir()
        patcher = patch("agent.session.SESSIONS_PATH", self.sessions)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch("agent.session.remove_workspace", lambda _session_id: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_parent_and_child_round_trip(self):
        parent = Session(_id="parent", title="Parent")
        parent.write()
        child = Session(
            _id="child",
            parent_id="parent",
            role="subagent",
            delegation_depth=1,
        )
        child.write()

        loaded = Session(_id="child")
        self.assertTrue(asyncio.run(loaded.load()))
        self.assertEqual(loaded.parent_id, "parent")
        self.assertEqual(loaded.role, "subagent")
        self.assertEqual(loaded.delegation_depth, 1)

        self.assertEqual([row["id"] for row in list_sessions()], ["parent"])
        self.assertEqual(
            {row["id"] for row in list_sessions(include_children=True)},
            {"parent", "child"},
        )
        self.assertEqual(latest_session_id(), "parent")

    def test_message_time_is_persisted_without_entering_model_context(self):
        session = Session(_id="timed")
        session.add({"role": "user", "content": "Hello"})
        session.write()

        loaded = Session(_id="timed")
        self.assertTrue(asyncio.run(loaded.load()))
        self.assertIn("created_at", loaded.history[0])
        self.assertEqual(loaded.messages(), [{"role": "user", "content": "Hello"}])

    def test_database_message_time_is_serialized_for_the_history_api(self):
        timestamp = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        row = {"role": "user", "content": "Hello", "created_at": timestamp}
        self.assertEqual(_message(row)["created_at"], timestamp.isoformat())

    def test_deleting_a_parent_cascades_to_children(self):
        Session(_id="parent").write()
        Session(_id="child", parent_id="parent", role="subagent").write()

        self.assertTrue(delete_session("parent"))
        self.assertFalse((self.sessions / "session_parent.json").exists())
        self.assertFalse((self.sessions / "session_child.json").exists())
        self.assertEqual(list_sessions(include_children=True), [])

    def test_orphan_child_is_not_latest(self):
        Session(_id="child", parent_id="missing", role="subagent").write()
        self.assertIsNone(latest_session_id())
        self.assertEqual(list_sessions(), [])
        self.assertEqual(
            [row["id"] for row in list_sessions(include_children=True)],
            ["child"],
        )
