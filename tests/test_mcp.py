"""Per-session MCP. The fake stdio server speaks Content-Length JSON-RPC."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from agent.loop import run_agent
from agent.mcp import close_session, schemas_for
from agent.registry import call_tool
from agent.session import Session
import agent.tools  # noqa: F401


_SERVER = textwrap.dedent("""
    import json, os, sys

    def read_message():
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\\r\\n", b"\\n"):
                break
            key, _, value = line.decode().partition(":")
            headers[key.strip().lower()] = value.strip()
        length = int(headers.get("content-length") or 0)
        if length <= 0:
            return None
        return json.loads(sys.stdin.buffer.read(length))

    def write_message(payload):
        body = json.dumps(payload).encode()
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
        sys.stdout.buffer.flush()

    while True:
        message = read_message()
        if message is None:
            break
        if "id" not in message:
            continue
        method = message.get("method")
        mid = message["id"]
        if method == "initialize":
            write_message({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "serverInfo": {"name": "demo", "version": "0"}}})
        elif method == "tools/list":
            write_message({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{
                "name": "echo",
                "description": "Echo text",
                "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            }]}})
        elif method == "tools/call":
            text = ((message.get("params") or {}).get("arguments") or {}).get("text", "")
            write_message({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"{text}:{os.getpid()}"}], "isError": False}})
        else:
            write_message({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "no"}})
""")


def _step(text, tool_calls=None):
    from agent.inference import ModelResponse
    message = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ModelResponse(output_text=text, message=message, usage={
        "input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
    })


class McpTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        root = Path(self._dir.name)
        script = root / "server.py"
        script.write_text(_SERVER, encoding="utf-8")
        config = root / "mcp.json"
        config.write_text(json.dumps({"servers": {
            "demo": {"command": sys.executable, "args": [str(script)]},
            "quiet": {"command": sys.executable, "args": [str(script)], "enabled": False},
        }}), encoding="utf-8")
        self._config = patch("agent.mcp.CONFIG_PATH", config)
        self._config.start()
        self.addCleanup(self._config.stop)
        self.addCleanup(self._close)

    def _close(self):
        from agent.mcp import _close_all
        _close_all()

    def test_session_gets_its_own_server(self):
        first = Session(_id="one")
        second = Session(_id="two", mcp=["demo"])
        self.assertTrue(
            any(item["name"] == "demo__echo" for item in schemas_for(first)))
        self.assertTrue(
            any(item["name"] == "demo__echo" for item in schemas_for(second)))
        left = call_tool("demo__echo", {"text": "hi"}, {"session_id": "one"})
        right = call_tool("demo__echo", {"text": "hi"}, {"session_id": "two"})
        self.assertTrue(left.startswith("hi:"))
        self.assertTrue(right.startswith("hi:"))
        self.assertNotEqual(left, right)
        skipped = Session(_id="three", mcp=[])
        self.assertEqual(schemas_for(skipped), [])

    def test_loop_calls_the_session_tool(self):
        session = Session(_id="loop")
        session.add({"role": "user", "content": "echo"})

        def fake(messages, tools):
            names = [tool.get("name") for tool in tools]
            if "tool_call" not in names or "demo__echo" in names:
                raise AssertionError(names)
            if not any(message.get("role") == "tool" for message in messages):
                return _step("", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "tool_call",
                        "arguments": json.dumps({"calls": [{
                            "name": "demo__echo",
                            "arguments": {"text": "ping"},
                        }]}),
                    },
                }])
            return _step("done")

        def script(messages, tools):
            response = fake(messages, tools)
            if response.output_text:
                yield ("token", response.output_text)
            yield ("response", response)

        with patch("agent.loop.iter_model", script):
            result = run_agent(session)
        self.assertEqual(result["final_response"], "done")
        tool_rows = [
            message for message in session.history if message.get("role") == "tool"]
        self.assertIn("ping:", tool_rows[0]["content"])
        close_session(session.id)


def _rpc(message, result):
    return json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode()


class DisplayNameTests(unittest.TestCase):
    def tearDown(self):
        from agent import mcp
        mcp._by_session.pop("labels", None)

    def test_title_or_tool_id(self):
        from agent import mcp
        from agent.routes.serializers import with_tool_titles as _with_tool_titles

        client = type("Client", (), {})()
        client.tools = {
            "tracker_crm_search": {"name": "tracker_crm_search", "title": "Поиск в CRM"},
            "tracker_fit_render": {"name": "tracker_fit_render", "title": "  "},
            "echo": {"name": "echo"},
        }
        mcp._by_session["labels"] = {"tracker": client}
        self.assertEqual(mcp.display_name(
            "labels", "tracker__tracker_crm_search"), "Поиск в CRM")
        self.assertEqual(mcp.display_name(
            "labels", "tracker__tracker_fit_render"), "tracker_fit_render")
        self.assertEqual(mcp.display_name("labels", "tracker__echo"), "echo")
        self.assertEqual(mcp.display_name("labels", "tracker__missing"), "missing")
        self.assertEqual(mcp.display_name(
            "other", "tracker__tracker_crm_search"), "tracker_crm_search")
        self.assertEqual(mcp.display_name("labels", "todo_list"), "todo_list")

        stored = {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "function": {"name": "tracker__tracker_crm_search", "arguments": "{}"},
            }],
        }
        public = _with_tool_titles("labels", [stored])
        self.assertEqual(public[0]["tool_calls"][0]["title"], "Поиск в CRM")
        self.assertNotIn("title", stored["tool_calls"][0])


class SharedServerTests(unittest.TestCase):
    """The file catalog is shared. A passed list is the only set that attaches."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        root = Path(self._dir.name)
        config = root / "mcp.json"
        config.write_text(json.dumps({
            "servers": {
                "common": {"command": "true", "url": "http://shared.test/mcp"},
                "private": {"command": "true"},
                "off": {"command": "true", "enabled": False},
            },
        }), encoding="utf-8")
        self._config = patch("agent.mcp.CONFIG_PATH", config)
        self._config.start()
        self.addCleanup(self._config.stop)

    def _names(self, selected, user_id=None):
        from agent.mcp import _selected
        return [name for name, _ in _selected(user_id, selected)]

    def test_passed_list_excludes_every_unnamed_server(self):
        self.assertEqual(self._names(["private"]), ["private"])

    def test_empty_list_excludes_the_shared_catalog(self):
        self.assertEqual(self._names([]), [])

    def test_omitted_list_keeps_every_enabled_shared_server(self):
        self.assertEqual(self._names(None), ["common", "private"])

    def test_disabled_shared_server_is_skipped(self):
        self.assertNotIn("off", self._names(None))


class RegistryTests(unittest.TestCase):
    """A user's servers join the shared catalog and replace the same name."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self._config = patch(
            "agent.mcp.CONFIG_PATH", Path(self._dir.name) / "missing.json"
        )
        self._config.start()
        self.addCleanup(self._config.stop)

    def _server(self, name="tracker", url="http://registry.test/mcp", enabled=True):
        return {"name": name, "url": url, "token": "secret", "enabled": enabled}

    def _shared_catalog(self):
        path = Path(self._dir.name) / "mcp.json"
        path.write_text(json.dumps({"servers": {
            "common": {"command": "true", "url": "http://shared.test/mcp"},
            "private": {"command": "true"},
            "off": {"command": "true", "enabled": False},
        }}), encoding="utf-8")
        return patch("agent.mcp.CONFIG_PATH", path)

    def test_registry_overrides_the_default_server(self):
        from agent.mcp import load_config

        with patch("agent.mcp.mcp_server_store.load", return_value=[self._server()]):
            config = load_config("user-1")
        self.assertEqual(config["tracker"].url, "http://registry.test/mcp")
        self.assertTrue(config["tracker"].enabled)
        self.assertEqual(config["tracker"].type, "remote")
        self.assertEqual(config["tracker"].origin, "user")
        self.assertFalse(config["tracker"].overrides_shared)

    def test_personal_server_keeps_the_rest_of_the_shared_catalog(self):
        from agent.mcp import catalog, load_config

        with self._shared_catalog(), patch(
            "agent.mcp.mcp_server_store.load", return_value=[self._server()],
        ):
            config = load_config("user-1")
            listed = catalog("user-1")
        self.assertEqual(config["common"].origin, "shared")
        self.assertEqual(config["tracker"].origin, "user")
        self.assertEqual(
            [(row["name"], row["origin"]) for row in listed],
            [("common", "shared"), ("private", "shared"), ("tracker", "user")],
        )

    def test_personal_server_replaces_a_shared_name(self):
        from agent.mcp import load_config

        with self._shared_catalog(), patch(
            "agent.mcp.mcp_server_store.load",
            return_value=[self._server(name="common", url="http://user.test/mcp")],
        ):
            config = load_config("user-1")
        self.assertEqual(config["common"].url, "http://user.test/mcp")
        self.assertEqual(config["common"].origin, "user")
        self.assertTrue(config["common"].overrides_shared)
        self.assertIn("private", config)

    def test_disabled_personal_server_hides_the_shared_name(self):
        from agent.mcp import _selected

        with self._shared_catalog(), patch(
            "agent.mcp.mcp_server_store.load",
            return_value=[self._server(name="common", enabled=False)],
        ):
            chosen = _selected("user-1", None)
        self.assertEqual([name for name, _ in chosen], ["private"])

    def test_shared_database_server_joins_the_catalog_without_its_token(self):
        from agent.mcp import load_config

        shared = {
            "name": "hub",
            "url": "http://hub.test/mcp",
            "token": "shared-secret",
            "enabled": True,
        }
        with patch("agent.mcp.mcp_server_store.load_shared", return_value=[shared]):
            config = load_config(None)
        self.assertEqual(config["hub"].origin, "shared")
        self.assertEqual(config["hub"].url, "http://hub.test/mcp")
        self.assertNotIn("shared-secret", json.dumps(config["hub"].model_dump()))

    def test_list_excludes_shared_servers_the_user_did_not_name(self):
        from agent.mcp import _selected

        with self._shared_catalog(), patch(
            "agent.mcp.mcp_server_store.load", return_value=[self._server()],
        ):
            chosen = _selected("user-1", ["common"])
        self.assertEqual([name for name, _ in chosen], ["common"])
        self.assertEqual(chosen[0][1]["origin"], "shared")

    def test_registry_is_not_used_without_a_user(self):
        from agent.mcp import load_config

        with patch("agent.mcp.mcp_server_store.load", return_value=[self._server()]) as load:
            config = load_config(None)
        load.assert_not_called()
        self.assertEqual(config, {})

    def test_selected_reads_the_registry(self):
        from agent.mcp import _selected

        with patch("agent.mcp.mcp_server_store.load", return_value=[self._server()]):
            chosen = _selected("user-1", ["tracker"])
        self.assertEqual([name for name, _ in chosen], ["tracker"])
        self.assertEqual(chosen[0][1]["url"], "http://registry.test/mcp")

    def test_disabled_registry_server_is_skipped(self):
        from agent.mcp import _selected

        with patch(
            "agent.mcp.mcp_server_store.load", return_value=[self._server(enabled=False)]
        ):
            chosen = _selected("user-1", ["tracker"])
        self.assertEqual(chosen, [])


if __name__ == "__main__":
    unittest.main()
