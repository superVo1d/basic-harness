"""Active turn registry: the newest message cancels the previous turn."""

from __future__ import annotations

import threading
import unittest

from agent.turns import TURNS, TurnRegistry


class TurnRegistryTests(unittest.TestCase):
    def setUp(self):
        TURNS.clear()

    def tearDown(self):
        TURNS.clear()

    def test_new_turn_cancels_the_previous_one(self):
        registry = TurnRegistry()
        first = registry.start("s")
        second = registry.start("s")
        self.assertTrue(first.cancel.is_set())
        self.assertFalse(second.cancel.is_set())
        self.assertTrue(registry.active("s"))
        self.assertIs(registry.cancel_for("s"), second.cancel)

    def test_finish_removes_only_the_current_turn(self):
        registry = TurnRegistry()
        first = registry.start("s")
        second = registry.start("s")
        registry.finish(first)
        self.assertIs(registry.cancel_for("s"), second.cancel)
        registry.finish(second)
        self.assertIsNone(registry.cancel_for("s"))

    def test_interrupt_sets_the_active_event(self):
        registry = TurnRegistry()
        turn = registry.start("s")
        self.assertTrue(registry.interrupt("s"))
        self.assertTrue(turn.cancel.is_set())
        self.assertFalse(registry.interrupt("s"))

    def test_wait_until_finished(self):
        registry = TurnRegistry()
        turn = registry.start("s")
        threading.Timer(0.05, lambda: registry.finish(turn)).start()
        self.assertTrue(registry.wait("s", 1))
        self.assertFalse(registry.active("s"))

    def test_a_full_registry_refuses_a_new_session_and_still_replaces_its_own(self):
        registry = TurnRegistry(max_turns=1, max_children=1)
        first = registry.start("a")
        self.assertIsNone(registry.start("b"))
        replacement = registry.start("a")
        self.assertIsNotNone(replacement)
        self.assertTrue(first.cancel.is_set())

    def test_child_cap_leaves_room_for_a_parent(self):
        registry = TurnRegistry(max_turns=4, max_children=1)
        self.assertIsNotNone(registry.start("parent"))
        self.assertIsNotNone(registry.start("child", child=True))
        self.assertIsNone(registry.start("another-child", child=True))
        self.assertIsNotNone(registry.start("second-parent"))

    def test_claim_reports_a_full_process(self):
        registry = TurnRegistry(max_turns=1, max_children=1)
        registry.start("busy")
        turn, claimed = registry.claim("other", threading.Event())
        self.assertIsNone(turn)
        self.assertFalse(claimed)

    def test_finishing_a_turn_frees_a_slot(self):
        registry = TurnRegistry(max_turns=1, max_children=1)
        turn = registry.start("busy")
        registry.finish(turn)
        self.assertIsNotNone(registry.start("next"))

    def test_stream_agent_uses_the_registered_cancel(self):
        from unittest.mock import patch

        from agent.loop import stream_agent
        from agent.session import Session

        turn = TURNS.start("auto-cancel")
        turn.cancel.set()
        session = Session(_id="auto-cancel",
                          history=[{"role": "user", "content": "go"}])
        try:
            with patch("agent.loop.iter_model", side_effect=AssertionError("model must not run")):
                events = list(stream_agent(session))
        finally:
            TURNS.finish(turn)
        self.assertEqual(events[-1]["kind"], "done")
        self.assertTrue(events[-1]["result"]["interrupted"])
        self.assertEqual(events[-1]["result"]["turn_exit_reason"], "cancelled")
