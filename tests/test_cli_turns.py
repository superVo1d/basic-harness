"""CLI prompt stays free while a turn runs; a new message cancels the old turn."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from agent import cli
from agent.session import Session
from agent.turns import TURNS


class CliInterruptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        TURNS.clear()
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self._sessions = patch("agent.session.SESSIONS_PATH", Path(self._dir.name))
        self._sessions.start()
        self.addCleanup(self._sessions.stop)

    async def asyncTearDown(self):
        TURNS.clear()

    async def test_new_message_cancels_the_running_turn(self):
        messages = deque(["first", "second", "exit"])
        seen: list[threading.Event] = []
        started = threading.Event()

        async def fake_read():
            return messages.popleft() if messages else "exit"

        def fake_play(session, cancel=None):
            seen.append(cancel)
            started.set()
            while not cancel.wait(0.01):
                pass
            return {
                "final_response": "",
                "completed": False,
                "partial": False,
                "failed": False,
                "interrupted": True,
                "error": None,
                "turn_exit_reason": "cancelled",
                "usage": {},
                "session_id": session.id,
            }

        with patch.object(cli, "read_message", fake_read), \
                patch.object(cli, "play", fake_play), \
                patch.object(cli.sys.stdin, "isatty", return_value=True):
            await cli._repl(Session(_id="cli-turn-test"))

        self.assertTrue(started.is_set())
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(event.is_set() for event in seen))
