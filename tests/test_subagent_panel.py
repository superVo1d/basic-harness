"""The subagent list recovers structured plans and completed statuses."""

import json
import unittest

from agent.routes.subagents import _last_todos, _latest_activity, _saved_status


class SubagentPanelTests(unittest.TestCase):
    def test_child_plan_uses_only_todo_tool_results(self):
        history = [
            {"role": "assistant", "tool_calls": [
                {"id": "todo", "function": {"name": "todo_list"}},
                {"id": "other", "function": {"name": "search"}},
            ]},
            {"role": "tool", "tool_call_id": "todo", "content": json.dumps({
                "todos": [{"id": "one", "content": "Check", "status": "completed"}],
            })},
            {"role": "tool", "tool_call_id": "other", "content": '{"todos": []}'},
        ]
        self.assertEqual(_last_todos(history)[0]["content"], "Check")

    def test_completed_child_status_survives_run_retention(self):
        history = [{"role": "tool", "content": json.dumps({
            "results": [{"session_id": "child", "status": "completed"}],
        })}]
        self.assertEqual(_saved_status(history, "child"), "completed")

    def test_latest_activity_is_not_a_completion_percentage(self):
        events = [{"event": "tool.started", "data": {"tool": "read_file"}}]
        self.assertEqual(_latest_activity(events), "read_file")
        events.append({"event": "message.delta", "data": {"text": "response"}})
        self.assertEqual(_latest_activity(events), "read_file")
