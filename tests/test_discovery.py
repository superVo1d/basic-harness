"""Deferred MCP tools stay out of the model schema list until search loads them."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from agent.discovery import dispatch, visible_tools


def _tool(name, description="Echo text", required=None):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": required or ["text"],
        },
    }


class DiscoveryTests(unittest.TestCase):
    def test_builtin_tools_stay_when_nothing_is_deferred(self):
        builtin = [_tool("todo_list", "Track tasks")]
        self.assertEqual(visible_tools(builtin, []), builtin)

    def test_mcp_schemas_become_a_bridge(self):
        visible = visible_tools([_tool("todo_list", "Track tasks")], [
                                _tool("demo__echo")])
        names = [tool["name"] for tool in visible]
        self.assertIn("todo_list", names)
        self.assertNotIn("demo__echo", names)
        self.assertEqual(names[-3:], ["tool_search", "tool_describe", "tool_call"])
        self.assertIn("demo__echo", visible[-3]["description"])

    def test_search_ranks_the_matching_tool(self):
        deferred = [
            _tool("demo__echo", "Echo text back"),
            _tool("tracker__create_issue", "Create an issue in the tracker"),
        ]
        payload = json.loads(
            dispatch("tool_search", {"queries": ["issues"]}, deferred, "s"))
        self.assertEqual(payload["results"][0]["matches"][0], "tracker__create_issue")
        self.assertEqual(payload["tools"]["tracker__create_issue"]
                         ["required"], ["text"])

    def test_describe_returns_the_schema(self):
        payload = json.loads(dispatch(
            "tool_describe", {"names": ["demo__echo", "missing"]}, [_tool("demo__echo")], "s"))
        self.assertIn("text", payload["tools"]["demo__echo"]
                      ["parameters"]["properties"])
        self.assertEqual(payload["not_found"], ["missing"])

    def test_tool_call_runs_the_deferred_tool(self):
        with patch("agent.registry.call_tool", return_value="ping:1") as call:
            payload = json.loads(dispatch("tool_call", {"calls": [{
                "name": "demo__echo",
                "arguments": {"text": "ping"},
            }]}, [_tool("demo__echo")], "s"))
        call.assert_called_once_with(
            "demo__echo", {"text": "ping"}, {"session_id": "s"})
        self.assertEqual(payload["results"][0]["content"], "ping:1")

    def test_tool_call_accepts_a_json_string(self):
        one = json.dumps({"name": "demo__echo", "arguments": {"text": "ping"}})
        many = json.dumps([{
            "name": "demo__echo",
            "arguments": json.dumps({"text": "pong"}),
        }])
        with patch("agent.registry.call_tool", return_value="ok") as call:
            first = json.loads(dispatch(
                "tool_call", {"calls": one}, [_tool("demo__echo")], "s"))
            second = json.loads(dispatch(
                "tool_call", {"calls": many}, [_tool("demo__echo")], "s"))
        self.assertEqual(first["results"][0]["content"], "ok")
        self.assertEqual(second["results"][0]["content"], "ok")
        self.assertEqual(call.call_args_list[1].args[1], {"text": "pong"})
        broken = json.loads(dispatch(
            "tool_call", {"calls": "not-json"}, [_tool("demo__echo")], "s"))
        self.assertEqual(broken["error"], "calls is required and must be an array")

    def test_unknown_tool_call_name_asks_for_search(self):
        with patch("agent.registry.call_tool") as call:
            payload = json.loads(dispatch(
                "tool_call",
                {"calls": [{"name": "read_file", "arguments": {}}]},
                [_tool("demo__echo")],
                "s",
            ))
        call.assert_not_called()
        message = payload["results"][0]["error"]
        self.assertIn("read_file", message)
        self.assertIn("deferred catalog", message)
        self.assertIn("tool_search", message)
        lowered = message.lower()
        self.assertNotIn("built-in", lowered)
        self.assertNotIn("builtin", lowered)
        self.assertNotIn("directly", lowered)

    def test_a_huge_catalog_collapses_to_server_names(self):
        deferred = [_tool(f"cloud__tool_{index:04d}", "x" * 40)
                    for index in range(1200)]
        visible = visible_tools([], deferred)
        description = visible[0]["description"]
        self.assertIn("cloud (", description)
        self.assertNotIn("cloud__tool_0:", description)
