"""Sessions, runs, and responses. No network beyond the local test server."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from hashlib import sha256
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import quote

from aiohttp.test_utils import TestClient, TestServer

from agent import artifacts as artifact_store
from agent.app import create_app
from agent.http.common import clear_locks
from agent.inference import ModelResponse
from agent.mcp import HttpClient
from agent.registry import REGISTRY, ToolEntry, call_tool
from agent.routes.runs import RUNS as _RUNS
from agent.session import Session
from agent.turns import TURNS
from agent.workspace import workspace_path


def _script(fake):
    def iter_model(messages, tools):
        response = fake(messages, tools)
        if response.output_text:
            yield ("token", response.output_text)
        yield ("response", response)
    return iter_model


def _step(text: str, tool_calls: list | None = None) -> ModelResponse:
    message = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ModelResponse(
        output_text=text,
        message=message,
        usage={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    )


def _events(text: str) -> list[tuple[str, dict]]:
    found = []
    name = "message"
    data: list[str] = []
    for line in text.splitlines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data.append(line.split(":", 1)[1].strip())
        elif line == "" and data:
            found.append((name, json.loads("\n".join(data))))
            name, data = "message", []
    return found


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        clear_locks()
        _RUNS.clear()
        TURNS.clear()
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        root = Path(self._dir.name)
        self._sessions = patch("agent.session.SESSIONS_PATH", root / "sessions")
        self._responses = patch(
            "agent.routes.common.RESPONSES_PATH", root / "responses")
        self._sessions.start()
        self._responses.start()
        self.addCleanup(self._sessions.stop)
        self.addCleanup(self._responses.stop)
        self.client = TestClient(TestServer(create_app()))
        await self.client.start_server()

    async def asyncTearDown(self):
        for run in list(_RUNS.values()):
            run.cancel.set()
        await self.client.close()
        _RUNS.clear()
        TURNS.clear()

    async def test_published_artifact_is_a_session_scoped_snapshot(self):
        root = Path(self._dir.name)
        with patch("agent.workspace.BASE_PATH", root):
            for session_id in ("publisher", "other"):
                response = await self.client.post(
                    "/api/v1/sessions", json={"id": session_id}
                )
                self.assertEqual(response.status, 201)

            workspace = workspace_path("publisher")
            source = workspace / "résumé.html"
            source.write_text("published bytes")
            (workspace / "link").symlink_to(root / "outside")
            (root / "outside").write_text("private")
            context = {"session_id": "publisher"}
            for path in ("../outside", "link"):
                rejected = json.loads(
                    call_tool("publish_artifact", {"path": path}, context)
                )
                self.assertIn("error", rejected)

            published = json.loads(call_tool(
                "publish_artifact", {"path": source.name}, context
            ))
            source.write_text("edited draft")
            expected_url = (
                f"/artifacts/publisher/{published['id']}/"
                f"{quote(source.name, safe='')}"
            )
            self.assertEqual(published["download_url"], expected_url)
            self.assertNotIn("/api/v1/", published["download_url"])
            base = "/api/v1/sessions/publisher/artifacts"
            response = await self.client.get(base)
            self.assertEqual((await response.json())["data"], [
                {key: value for key, value in published.items() if key != "local_path"}
            ])

            response = await self.client.get(published["download_url"])
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.read(), b"published bytes")
            guessed = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
            self.assertEqual(response.headers["Content-Type"], guessed)
            self.assertTrue(
                response.headers["Content-Disposition"].startswith("inline")
            )
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            api = await self.client.get(f"{base}/{published['id']}")
            self.assertEqual(api.status, 200)
            self.assertEqual(await api.read(), b"published bytes")
            self.assertEqual(
                api.headers["Content-Type"], "application/octet-stream"
            )
            self.assertTrue(
                api.headers["Content-Disposition"].startswith("attachment")
            )
            response = await self.client.get(
                f"/api/v1/sessions/other/artifacts/{published['id']}"
            )
            self.assertEqual(response.status, 404)
            await self.client.delete("/api/v1/sessions/publisher")
            self.assertFalse((root / "data/artifacts/publisher").exists())

    async def test_public_artifact_url_serves_an_image_without_auth(self):
        root = Path(self._dir.name)
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        with patch("agent.workspace.BASE_PATH", root):
            for session_id in ("publisher", "other"):
                response = await self.client.post(
                    "/api/v1/sessions", json={"id": session_id}
                )
                self.assertEqual(response.status, 201)
            workspace = workspace_path("publisher")
            (workspace / "shot.png").write_bytes(png)
            published = json.loads(call_tool(
                "publish_artifact",
                {"path": "shot.png"},
                {"session_id": "publisher", "user_id": "alice"},
            ))
            owner = sha256(b"alice").hexdigest()
            stored = (
                root / "data" / "artifacts" / "publisher"
                / owner / published["id"] / "shot.png"
            )
            self.assertTrue(stored.is_file())
            self.assertNotIn(owner, published["download_url"])
            self.assertNotIn("alice", published["download_url"])
            self.assertTrue(
                published["download_url"].endswith(f"/{published['id']}/shot.png")
            )

            response = await self.client.get(published["download_url"])
            self.assertEqual(response.status, 200)
            self.assertIsNone(response.request_info.headers.get("Authorization"))
            self.assertEqual(await response.read(), png)
            self.assertEqual(response.headers["Content-Type"], "image/png")
            self.assertTrue(
                response.headers["Content-Disposition"].startswith("inline")
            )
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")

            mismatch = published["download_url"].rsplit("/", 1)[0] + "/other.png"
            self.assertEqual((await self.client.get(mismatch)).status, 404)
            bad_id = f"/artifacts/publisher/{'z' * 32}/shot.png"
            self.assertEqual((await self.client.get(bad_id)).status, 404)
            other = await self.client.get(
                f"/api/v1/sessions/other/artifacts/{published['id']}"
            )
            self.assertEqual(other.status, 404)

    async def test_ready_reports_sandbox_backend(self):
        from agent.sandbox import available as sandbox_available
        response = await self.client.get("/ready")
        body = await response.json()
        self.assertEqual(response.status, 200)
        self.assertIn(body["sandbox"], {"seatbelt", "bubblewrap", "none"})
        self.assertEqual(body["sandbox"] != "none", sandbox_available())

    async def test_session_crud_and_messages(self):
        created = await self.client.post("/api/v1/sessions", json={"id": "box", "title": "Box"})
        body = await created.json()
        self.assertEqual(created.status, 201)
        self.assertEqual(body["id"], "box")
        self.assertEqual(body["title"], "Box")
        self.assertEqual(body["messages"], 0)

        listed = await self.client.get("/api/v1/sessions")
        rows = await listed.json()
        self.assertEqual(listed.status, 200)
        self.assertEqual(rows["data"][0]["id"], "box")

        patched = await self.client.patch("/api/v1/sessions/box", json={"title": "Renamed"})
        self.assertEqual((await patched.json())["title"], "Renamed")

        session = Session(_id="box")
        await session.load()
        session.summary = "old"
        session.summary_upto = 0
        session.add({"role": "user", "content": "kept"})
        await session.save()
        live = await self.client.get("/api/v1/sessions/box/messages")
        folded = await self.client.get("/api/v1/sessions/box/messages?include_compacted=true")
        live_rows = (await live.json())["data"]
        self.assertEqual(live_rows[0]["role"], "user")
        self.assertEqual(live_rows[0]["content"], "kept")
        self.assertTrue(live_rows[0]["created_at"])
        self.assertEqual((await folded.json())["summary"], "old")

        removed = await self.client.delete("/api/v1/sessions/box")
        self.assertEqual(removed.status, 200)
        missing = await self.client.get("/api/v1/sessions/box")
        self.assertEqual(missing.status, 404)

    async def test_bad_session_id_is_rejected(self):
        resp = await self.client.post("/api/v1/sessions", json={"id": "../x"})
        self.assertEqual(resp.status, 400)

    async def test_chat_appends_a_turn(self):
        await self.client.post("/api/v1/sessions", json={"id": "talk"})
        seen = []

        def fake(messages, tools):
            seen.append(messages)
            return _step("one" if len(seen) == 1 else "two")

        with patch("agent.loop.iter_model", _script(fake)):
            first = await self.client.post("/api/v1/sessions/talk/chat", json={"input": "hi"})
            second = await self.client.post("/api/v1/sessions/talk/chat", json={
                "input": "again", "instructions": "be brief",
            })
        first_body = await first.json()
        second_body = await second.json()
        self.assertEqual(first.status, 200)
        self.assertEqual(first_body["status"], "completed")
        self.assertEqual(first_body["output"], "one")
        self.assertEqual(second_body["output"], "two")
        users = [msg.get("content") for msg in seen[1] if msg["role"] == "user"]
        self.assertEqual(users, ["hi", "again"])
        self.assertIn("be brief", seen[1][0]["content"])

    async def test_new_message_interrupts_the_running_turn(self):
        await self.client.post("/api/v1/sessions", json={"id": "interrupt"})
        calls = []
        started = threading.Event()

        def fake(messages, tools):
            calls.append(1)
            if len(calls) == 1:
                started.set()
                time.sleep(0.2)
                return _step("late")
            return _step("second")

        with patch("agent.loop.iter_model", _script(fake)):
            first = asyncio.create_task(self.client.post(
                "/api/v1/sessions/interrupt/chat", json={"input": "first"},
            ))
            await asyncio.to_thread(started.wait, 1)
            second = await self.client.post(
                "/api/v1/sessions/interrupt/chat", json={"input": "second"},
            )
            first_resp = await first

        first_body = await first_resp.json()
        second_body = await second.json()
        self.assertEqual(first_resp.status, 200)
        self.assertEqual(second.status, 200)
        self.assertEqual(first_body["output"], "late")
        self.assertEqual(first_body["status"], "cancelled")
        self.assertEqual(second_body["output"], "second")
        self.assertEqual(second_body["status"], "completed")

    async def test_chat_stream_emits_the_answer(self):
        await self.client.post("/api/v1/sessions", json={"id": "live"})
        with patch("agent.loop.iter_model", _script(lambda messages, tools: _step("hello"))):
            resp = await self.client.post("/api/v1/sessions/live/chat/stream", json={"input": "hi"})
            text = await resp.text()
        events = _events(text)
        self.assertEqual(resp.status, 200)
        self.assertEqual(events[0], ("assistant.delta", {"text": "hello"}))
        self.assertEqual(events[-1][0], "run.completed")
        self.assertEqual(events[-1][1]["output"], "hello")
        self.assertEqual(events[-1][1]["status"], "completed")

    async def test_stream_writes_history_before_the_turn_ends(self):
        await self.client.post("/api/v1/sessions", json={"id": "live"})
        seen = {}

        def fake(messages, tools):
            if not any(msg.get("role") == "tool" for msg in messages):
                return _step("", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"},
                }])
            return _step("done")

        def tool(name, kwargs, ctx):
            path = Path(self._dir.name) / "sessions" / "session_live.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            seen["roles"] = [row["role"] for row in saved["history"]]
            return "{}"

        with patch("agent.loop.iter_model", _script(fake)), \
                patch("agent.loop.call_tool", tool):
            resp = await self.client.post("/api/v1/sessions/live/chat/stream", json={"input": "hi"})
            await resp.text()
        self.assertEqual(resp.status, 200)
        self.assertEqual(seen["roles"], ["user", "assistant"])

    async def test_chat_missing_session_is_not_found(self):
        resp = await self.client.post("/api/v1/sessions/missing/chat", json={"input": "hi"})
        self.assertEqual(resp.status, 404)

    async def test_run_replays_events_and_keeps_the_session(self):
        with patch("agent.loop.iter_model", _script(lambda messages, tools: _step("pong"))):
            created = await self.client.post("/api/v1/runs", json={
                "input": "ping", "session_id": "runbox",
            })
            body = await created.json()
            self.assertEqual(created.status, 202)
            self.assertEqual(body["status"], "started")
            run_id = body["run_id"]
            status = {}
            for _ in range(50):
                polled = await self.client.get(f"/api/v1/runs/{run_id}")
                status = await polled.json()
                if status["status"] in ("completed", "failed", "cancelled"):
                    break
                await _nap()
        self.assertEqual(status["object"], "agent.run")
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["output"], "pong")
        self.assertEqual(status["session_id"], "runbox")
        events = await self.client.get(f"/api/v1/runs/{run_id}/events")
        names = [name for name, _payload in _events(await events.text())]
        self.assertIn("message.delta", names)
        self.assertEqual(names[-1], "run.completed")
        messages = await self.client.get("/api/v1/sessions/runbox/messages")
        roles = [row["role"] for row in (await messages.json())["data"]]
        self.assertEqual(roles, ["user", "assistant"])

    async def test_run_history_is_replaced_then_the_input_is_appended(self):
        seen = []

        def fake(messages, tools):
            seen.append([msg.get("content")
                        for msg in messages if msg["role"] == "user"])
            return _step("ok")

        with patch("agent.loop.iter_model", _script(fake)):
            created = await self.client.post("/api/v1/runs", json={
                "session_id": "hist",
                "input": "next",
                "conversation_history": [
                    {"role": "user", "content": "old"},
                    {"role": "assistant", "content": "was"},
                ],
            })
            run_id = (await created.json())["run_id"]
            await _wait_run(self.client, run_id)
        self.assertEqual(seen, [["old", "next"]])

    async def test_stop_cancels_a_running_turn(self):
        def hanging(session, budget=20, cancel=None):
            yield {"kind": "token", "text": "partial"}
            deadline = time.time() + 2
            while cancel is None or not cancel.is_set():
                if time.time() > deadline:
                    break
                time.sleep(0.01)
            yield {"kind": "done", "result": {
                "final_response": "partial",
                "messages": [],
                "completed": False,
                "partial": True,
                "failed": False,
                "interrupted": cancel is not None and cancel.is_set(),
                "error": None,
                "turn_exit_reason": "cancelled",
                "usage": {},
                "session_id": session.id,
            }}

        with patch("agent.loop.stream_agent", hanging):
            created = await self.client.post("/api/v1/runs", json={"input": "go", "session_id": "stopme"})
            run_id = (await created.json())["run_id"]
            await _nap()
            stopped = await self.client.post(f"/api/v1/runs/{run_id}/stop")
            self.assertEqual(stopped.status, 202)
            status = await _wait_run(self.client, run_id)
        self.assertEqual(status["status"], "cancelled")
        again = await self.client.post(f"/api/v1/runs/{run_id}/stop")
        self.assertEqual(again.status, 409)

    async def test_profile_preview_and_launch_freeze_instructions_and_skill_selection(self):
        from agent.schemas.response import MCPConfig

        root = Path(self._dir.name)
        for origin, name, description in (
            ("shared", "review", "Shared review skill"),
            ("user", "review", "Personal override"),
            ("user", "other", "Unselected skill"),
        ):
            directory = root / origin / name
            directory.mkdir(parents=True)
            (directory / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {description}\n---\n{description}\n",
            )

        config = {
            "name": "Review",
            "instructions": "Use snapshot instructions.",
            "mcp": [],
            "skills": [{"name": "review", "origin": "shared"}],
        }
        with (
            patch("agent.repos.profiles.PROFILES_PATH", root / "profiles"),
            patch("agent.skills.SHARED_ROOT", root / "shared"),
            patch("agent.skills.USER_ROOT", root / "user"),
            patch("agent.mcp.load_config", return_value={
                "shared": MCPConfig(url="http://example.invalid/mcp", shared=True),
            }),
            patch("agent.mcp.HttpClient.start") as start,
        ):
            saved = await self.client.post("/api/v1/profiles", json=config)
            self.assertEqual(saved.status, 201)
            profile_id = (await saved.json())["id"]
            profile = f"/api/v1/profiles/{profile_id}"
            response = await self.client.get(profile + "/preview")
            preview = await response.json()
            self.assertEqual(preview["available"]["skills"][0]["origin"], "shared")
            self.assertEqual(preview["missing"], {"mcp": [], "skills": []})

            launch = await self.client.post("/api/v1/sessions", json={"profile_id": profile_id})
            self.assertEqual(launch.status, 201)
            session = (await launch.json())["id"]
            path = f"/api/v1/sessions/{session}"
            self.assertEqual((await self.client.put(
                profile, json={
                    **config, "instructions": "New instructions.", "skills": []},
            )).status, 200)
            self.assertEqual((await self.client.delete(profile)).status, 200)
            self.assertEqual((await self.client.patch(path, json={"mcp": ["shared"]})).status, 409)

            skills = await self.client.get("/api/v1/skills", params={"session_id": session})
            self.assertEqual(
                [(row["name"], row["origin"]) for row in (await skills.json())["data"]],
                [("review", "shared")],
            )
            seen = []

            def fake(messages, tools):
                prompt = messages[0]["content"]
                self.assertIn("Use snapshot instructions.", prompt)
                self.assertIn("Shared review skill", prompt)
                self.assertNotIn("New instructions.", prompt)
                self.assertNotIn("Unselected skill", prompt)
                self.assertNotIn("skill_manage", {tool["name"] for tool in tools})
                seen.append(prompt)
                return _step("reviewed")

            with patch("agent.loop.iter_model", _script(fake)):
                chat = await self.client.post(path + "/chat", json={
                    "input": "go", "instructions": "Turn override.",
                })
                self.assertEqual((await chat.json())["output"], "reviewed")
                child = await self.client.post(path + "/subagents", json={"goal": "Review"})
                self.assertEqual(child.status, 202)
                self.assertEqual(
                    (await _wait_run(self.client, (await child.json())["run_id"]))["output"],
                    "reviewed",
                )
            self.assertIn("Turn override.", seen[0])
            self.assertEqual(len(seen), 2)
            start.assert_not_called()

    async def test_profile_missing_resources_are_reported_and_block_launch(self):
        path = Path(self._dir.name) / "profiles"
        with patch("agent.repos.profiles.PROFILES_PATH", path):
            created = await self.client.post("/api/v1/profiles", json={
                "name": "Broken", "mcp": ["missing-server"],
                "skills": [{"name": "missing-skill", "origin": "user"}],
            })
            profile_id = (await created.json())["id"]
            response = await self.client.get(f"/api/v1/profiles/{profile_id}/preview")
            missing = (await response.json())["missing"]
            self.assertEqual(missing["mcp"], ["missing-server"])
            self.assertEqual(missing["skills"], [
                             {"name": "missing-skill", "origin": "user"}])
            response = await self.client.post("/api/v1/sessions", json={"profile_id": profile_id})
            self.assertEqual(response.status, 409)

    async def test_delegate_tool_runs_parallel_isolated_children(self):
        await self.client.post("/api/v1/sessions", json={"id": "delegate_parent"})
        parent = "/api/v1/sessions/delegate_parent"
        both_started = threading.Event()
        children = []
        child_lock = threading.Lock()

        def fake(messages, tools):
            system = messages[0]["content"]
            tool_results = [row["content"] for row in messages if row["role"] == "tool"]
            if "# Subagent" in system:
                with child_lock:
                    children.append((messages[1:], [tool["name"] for tool in tools]))
                    if len(children) == 2:
                        both_started.set()
                if not both_started.wait(2):
                    raise RuntimeError("Children did not run in parallel")
                return _step(messages[-1]["content"].splitlines()[1] + " done")
            if tool_results:
                outputs = json.loads(tool_results[-1])["results"]
                return _step(", ".join(row["output"] for row in outputs))
            return _step("", [{
                "id": "delegate",
                "type": "function",
                "function": {"name": "delegate_task", "arguments": json.dumps({
                    "tasks": [{"goal": "Alpha", "context": "Fact A"}, {"goal": "Beta"}],
                })},
            }])

        with patch("agent.loop.iter_model", _script(fake)):
            response = await asyncio.wait_for(self.client.post(
                parent + "/chat", json={"input": "Private parent input"},
            ), 5)
            result = await response.json()
        self.assertEqual(result["output"], "Alpha done, Beta done")
        for messages, names in children:
            self.assertEqual(len(messages), 1)
            self.assertNotIn("Private parent input", messages[0]["content"])
            self.assertNotIn("delegate_task", names)
            self.assertNotIn("clarify", names)

        response = await self.client.get(parent + "/subagents")
        rows = (await response.json())["data"]
        self.assertEqual({row["title"] for row in rows}, {"Alpha", "Beta"})
        for row in rows:
            self.assertEqual(row["parent_id"], "delegate_parent")
            self.assertEqual(row["status"], "completed")
            history = await self.client.get(f"{parent}/subagents/{row['id']}/messages")
            transcript = await history.json()
            self.assertEqual(transcript["status"], "completed")
            self.assertEqual(len(transcript["data"]), 2)
            wrong_parent = await self.client.get(f"{parent}/subagents/delegate_parent/messages")
            self.assertEqual(wrong_parent.status, 404)

    async def test_stopping_parent_signals_delegated_children(self):
        await self.client.post("/api/v1/sessions", json={"id": "stop_parent"})
        parent = "/api/v1/sessions/stop_parent"
        child_tool_started = threading.Event()
        release = threading.Event()

        def blocking():
            child_tool_started.set()
            release.wait(5)
            return "{}"

        def fake(messages, tools):
            child = "# Subagent" in messages[0]["content"]
            return _step("", [{
                "id": "tool",
                "type": "function",
                "function": {
                    "name": "subagent_blocker" if child else "delegate_task",
                    "arguments": "{}" if child else '{"goal":"Child task"}',
                },
            }])

        entry = ToolEntry("subagent_blocker", {"name": "subagent_blocker"}, blocking)
        with patch.dict(REGISTRY, {entry.name: entry}), \
                patch("agent.loop.iter_model", _script(fake)):
            chat = asyncio.create_task(self.client.post(
                parent + "/chat", json={"input": "go"}))
            try:
                self.assertTrue(await asyncio.to_thread(child_tool_started.wait, 2))
                listing = await self.client.get(parent + "/subagents")
                child = (await listing.json())["data"][0]
                stopped = await self.client.post(parent + "/stop")
                self.assertEqual(stopped.status, 202)
                response = await asyncio.wait_for(chat, 2)
                self.assertEqual((await response.json())["status"], "cancelled")
                status = await asyncio.wait_for(_wait_run(self.client, child["run_id"]), 2)
                self.assertEqual(status["status"], "cancelled")
            finally:
                release.set()

    async def test_client_can_start_and_inspect_a_subagent(self):
        await self.client.post("/api/v1/sessions", json={"id": "client_parent"})
        route = "/api/v1/sessions/client_parent/subagents"
        with patch("agent.loop.iter_model", _script(lambda messages, tools: _step("child result"))):
            response = await self.client.post(route, json={"goal": "Review", "context": "Inputs"})
            self.assertEqual(response.status, 202)
            child = await response.json()
            status = await _wait_run(self.client, child["run_id"])
        self.assertEqual(status["output"], "child result")
        descendant = await self.client.post(
            f"/api/v1/sessions/{child['session_id']}/subagents", json={"goal": "Nested"},
        )
        self.assertEqual(descendant.status, 409)
        listing = await self.client.get(route)
        self.assertEqual((await listing.json())["data"][0]["run_id"], child["run_id"])

    async def test_session_queue_drains_after_chat_in_fifo_order(self):
        await self.client.post("/api/v1/sessions", json={"id": "queue_test"})
        session_path = "/api/v1/sessions/queue_test"
        queue_path = session_path + "/queue"
        entered = threading.Event()
        release = threading.Event()
        seen = []

        def fake(messages, tools):
            inputs = [row["content"] for row in messages if row["role"] == "user"]
            seen.append(inputs)
            if inputs == ["active"]:
                entered.set()
                release.wait(5)
            return _step("done")

        with patch("agent.loop.iter_model", _script(fake)), \
                patch("agent.routes.runs.QUEUE_LIMIT", 3):
            chat = asyncio.create_task(self.client.post(
                session_path + "/chat", json={"input": "active"},
            ))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                run_ids = []
                for position, prompt in enumerate(("first", "discard", "second"), 1):
                    receipt = await self.client.post(queue_path, json={"input": prompt})
                    self.assertEqual(receipt.status, 202)
                    data = await receipt.json()
                    self.assertEqual(
                        (data["status"], data["position"]), ("queued", position))
                    run_ids.append(data["run_id"])

                full = await self.client.post(queue_path, json={"input": "overflow"})
                self.assertEqual(full.status, 429)
                self.assertEqual((await full.json())["error"]["code"], "queue_full")

                first, discarded, second = run_ids
                wrong_session = await self.client.delete(
                    f"/api/v1/sessions/another/queue/{discarded}",
                )
                self.assertEqual(wrong_session.status, 404)
                cancelled = await self.client.delete(f"{queue_path}/{discarded}")
                self.assertEqual((await cancelled.json())["status"], "cancelled")
                replay = await self.client.get(f"/api/v1/runs/{discarded}/events")
                self.assertEqual(_events(await replay.text())[-1][0], "run.cancelled")

                listing = await self.client.get(queue_path)
                waiting = (await listing.json())["data"]
                self.assertEqual(
                    [(r["run_id"], r["input"], r["position"]) for r in waiting],
                    [(first, "first", 1), (second, "second", 2)],
                )
                self.assertEqual(seen, [["active"]])
                self.assertFalse(TURNS.cancel_for("queue_test").is_set())
            finally:
                release.set()
                response = await chat

            self.assertEqual((await response.json())["status"], "completed")
            for run_id in (first, second):
                status = await asyncio.wait_for(_wait_run(self.client, run_id), 2)
                self.assertEqual(status["status"], "completed")
            self.assertEqual(seen, [["active"], ["active", "first"], [
                             "active", "first", "second"]])
            listing = await self.client.get(queue_path)
            self.assertEqual((await listing.json())["data"], [])

    async def test_session_queue_stays_paused_until_resumed(self):
        await self.client.post("/api/v1/sessions", json={"id": "paused_queue"})
        path = "/api/v1/sessions/paused_queue/queue"
        paused = await self.client.post(path + "/pause")
        self.assertEqual(await paused.json(), {"paused": True})

        with patch("agent.loop.iter_model", _script(lambda *_: _step("done"))):
            receipt = await self.client.post(path, json={"input": "wait"})
            run_id = (await receipt.json())["run_id"]
            listing = await self.client.get(path)
            snapshot = await listing.json()
            self.assertTrue(snapshot["paused"])
            self.assertIsNone(snapshot["active"])
            self.assertEqual([item["run_id"] for item in snapshot["data"]], [run_id])

            resumed = await self.client.post(path + "/resume")
            self.assertEqual(await resumed.json(), {"paused": False})
            status = await asyncio.wait_for(_wait_run(self.client, run_id), 2)
            self.assertEqual(status["status"], "completed")

    async def test_reapplying_mcp_during_an_active_turn_does_not_wait(self):
        path = "/api/v1/sessions/mcpreconnect"
        await self.client.post("/api/v1/sessions", json={"id": "mcpreconnect", "mcp": []})
        release = threading.Event()

        def fake(messages, tools):
            release.wait(4)
            return _step("answer")

        with patch("agent.loop.iter_model", _script(fake)):
            async with self.client.ws_connect(path + "/ws") as socket:
                await socket.receive_json(timeout=2)  # queue snapshot
                await socket.send_json({"type": "turn", "input": "active"})
                self.assertEqual((await socket.receive_json(timeout=2))["event"], "turn.started")
                try:
                    updated = await asyncio.wait_for(self.client.patch(path, json={"mcp": []}), 1)
                    self.assertEqual(updated.status, 200)
                    async with self.client.ws_connect(path + "/ws") as reopened:
                        self.assertEqual(
                            (await reopened.receive_json(timeout=1))["event"], "turn.started"
                        )
                finally:
                    release.set()

    async def test_queue_start_promotes_selected_without_dropping_other_messages(self):
        path = "/api/v1/sessions/promotequeue"
        await self.client.post("/api/v1/sessions", json={"id": "promotequeue"})
        await self.client.post(path + "/queue/pause")
        async with self.client.ws_connect(path + "/ws") as socket:
            await socket.receive_json(timeout=2)
            await socket.send_json({"type": "queue.add", "input": "first"})
            first = (await socket.receive_json(timeout=2))["data"]["data"][0]
            await socket.send_json({"type": "queue.add", "input": "second"})
            second = (await socket.receive_json(timeout=2))["data"]["data"][1]
            with patch("agent.routes.ws.resume_queue") as resume:
                await socket.send_json({"type": "queue.start", "run_id": second["run_id"]})
                snapshot = (await socket.receive_json(timeout=2))["data"]
                self.assertEqual(
                    [row["run_id"] for row in snapshot["data"]],
                    [second["run_id"], first["run_id"]],
                )
                resume.assert_called_once()
            await socket.send_json({"type": "queue.start", "run_id": "missing"})
            self.assertEqual((await socket.receive_json(timeout=2))["event"], "queue.error")

    async def test_websocket_resumes_queue_and_replays_active_turn(self):
        path = "/api/v1/sessions/wsqueue"
        await self.client.post("/api/v1/sessions", json={"id": "wsqueue"})
        release = threading.Event()

        def fake(messages, tools):
            if messages[-1]["content"] == "active":
                release.wait(4)
            return _step("answer")

        async def event(socket, name):
            while True:
                item = await socket.receive_json(timeout=3)
                if item["event"] == name:
                    return item["data"]

        with patch("agent.loop.iter_model", _script(fake)):
            async with self.client.ws_connect(path + "/ws") as socket:
                await socket.send_json({"type": "turn", "input": "active"})
                self.assertEqual((await event(socket, "turn.started"))["user_index"], 1)
                async with self.client.ws_connect(path + "/ws") as reopened:
                    self.assertEqual((await event(reopened, "turn.started"))["input"], "active")
                await socket.send_json({"type": "queue.add", "input": "next"})
                self.assertEqual((await event(socket, "queue.updated"))["data"][0]["input"], "next")
                await socket.send_json({"type": "queue.add", "input": "discard"})
                updated = await event(socket, "queue.updated")
                await socket.send_json({"type": "queue.cancel", "run_id": updated["data"][1]["run_id"]})
                self.assertEqual(len((await event(socket, "queue.updated"))["data"]), 1)
                await socket.send_json({"type": "stop"})
                self.assertTrue((await event(socket, "queue.updated"))["paused"])
                release.set()
                await event(socket, "run.cancelled")

            async with self.client.ws_connect(path + "/ws") as socket:
                self.assertEqual((await event(socket, "turn.started"))["input"], "active")
                self.assertTrue((await event(socket, "queue.updated"))["paused"])
                await socket.send_json({"type": "queue.resume"})
                started = await event(socket, "turn.started")
                self.assertEqual((started["input"], started["user_index"]), ("next", 2))
                self.assertEqual((await event(socket, "assistant.delta"))["text"], "answer")
                self.assertEqual((await event(socket, "run.completed"))["run_id"], started["run_id"])

    async def test_stop_during_tool_and_read_live_transcript(self):
        for name in ("local_regression", "mock__blocking"):
            with self.subTest(tool=name):
                started = threading.Event()
                release = threading.Event()
                finished = threading.Event()
                calls = []

                def blocking(**kwargs):
                    calls.append(kwargs)
                    started.set()
                    try:
                        release.wait(5)
                        return "{}"
                    finally:
                        finished.set()

                def fake(messages, tools):
                    self.assertEqual(messages[-1]["content"], "run the tool")
                    return _step("", [{
                        "id": "call_pending",
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }])

                local = ToolEntry(name, {"name": name}, blocking)
                local_entries = {name: local} if name == "local_regression" else {}
                remote = HttpClient("mock", {"url": "http://example.invalid/mcp"}, name)
                remote.tools = {"blocking": {"name": "blocking", "inputSchema": {}}}

                def slow_post(payload, timeout):
                    blocking(payload=payload)
                    return {"result": {"content": [{"type": "text", "text": "late"}]}}

                clients = {name: {"mock": remote}} if not local_entries else {}
                with patch.dict(REGISTRY, local_entries), \
                        patch.object(Session, "track"), \
                        patch("agent.loop.iter_model", _script(fake)), \
                        patch.dict("agent.mcp._by_session", clients), \
                        patch.object(remote, "_post", side_effect=slow_post):
                    try:
                        created = await self.client.post("/api/v1/runs", json={
                            "session_id": name, "input": "run the tool",
                        })
                        run_id = (await created.json())["run_id"]
                        self.assertTrue(await asyncio.to_thread(started.wait, 2))
                        path = f"/api/v1/sessions/{name}/messages"
                        response = await asyncio.wait_for(self.client.get(path), 1)
                        live = (await response.json())["data"]
                        self.assertEqual([row["role"]
                                         for row in live], ["user", "assistant"])
                        self.assertEqual(live[1]["tool_calls"][0]["id"], "call_pending")

                        stopped = await self.client.post(f"/api/v1/runs/{run_id}/stop")
                        self.assertEqual(stopped.status, 202)
                        status = await asyncio.wait_for(_wait_run(self.client, run_id), 1)
                        self.assertEqual(status["status"], "cancelled")
                        self.assertFalse(finished.is_set())
                        self.assertEqual(len(calls), 1)

                        response = await self.client.get(path)
                        saved = (await response.json())["data"]
                        self.assertEqual([row["role"] for row in saved], [
                                         "user", "assistant", "tool"])
                        self.assertEqual(saved[-1]["tool_call_id"], "call_pending")
                    finally:
                        release.set()
                        await asyncio.to_thread(finished.wait, 1)

    async def test_response_replays_finished_tool_calls_and_chains(self):
        def fake(messages, tools):
            users = [msg.get("content") for msg in messages if msg["role"] == "user"]
            pending = not any(msg.get("role") == "tool" for msg in messages)
            if pending and users == ["look"]:
                return _step("", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"},
                }])
            return _step("done")

        with patch("agent.loop.iter_model", _script(fake)), \
                patch("agent.loop.call_tool", return_value='{"ok": true}'):
            first = await self.client.post("/api/v1/responses", json={"input": "look"})
            body = await first.json()
            self.assertEqual(first.status, 200)
            kinds = [item["type"] for item in body["output"]]
            self.assertEqual(
                kinds, ["function_call", "function_call_output", "message"])
            self.assertEqual(body["output"][0]["status"], "completed")
            self.assertEqual(body["output"][0]["name"], "todo_list")
            self.assertEqual(body["output"][1]["output"], '{"ok": true}')
            self.assertEqual(body["output"][2]["content"][0]["text"], "done")
            second = await self.client.post("/api/v1/responses", json={
                "input": "more",
                "previous_response_id": body["id"],
            })
        chained = await second.json()
        self.assertEqual(second.status, 200)
        self.assertEqual(chained["previous_response_id"], body["id"])
        self.assertEqual(chained["session_id"], body["session_id"])
        fetched = await self.client.get(f"/api/v1/responses/{body['id']}")
        self.assertEqual(fetched.status, 200)
        removed = await self.client.delete(f"/api/v1/responses/{body['id']}")
        self.assertEqual((await removed.json())["deleted"], True)
        gone = await self.client.get(f"/api/v1/responses/{body['id']}")
        self.assertEqual(gone.status, 404)

    async def test_response_stream_ends_completed(self):
        with patch("agent.loop.iter_model", _script(lambda messages, tools: _step("streamed"))):
            resp = await self.client.post("/api/v1/responses", json={"input": "hi", "stream": True})
            body = await resp.text()
        events = _events(body)
        names = [name for name, _payload in events]
        self.assertEqual(names[0], "response.created")
        self.assertIn("response.output_text.delta", names)
        self.assertEqual(names[-1], "response.completed")
        self.assertEqual(events[-1][1]["status"], "completed")
        self.assertEqual(events[-1][1]["output"][-1]["content"][0]["text"], "streamed")


class ArtifactUrlTests(unittest.TestCase):
    def test_public_url_prefixes_the_configured_base(self):
        with patch("agent.artifacts.Settings") as settings:
            settings.return_value.artifact_base_url = "https://files.example/hub/"
            url = artifact_store._download_url("box", "ab" * 16, "my file.png")
        self.assertEqual(
            url,
            "https://files.example/hub/artifacts/box/"
            + ("ab" * 16)
            + "/my%20file.png",
        )

    def test_blank_base_stays_root_relative(self):
        with patch("agent.artifacts.Settings") as settings:
            settings.return_value.artifact_base_url = "  "
            url = artifact_store._download_url("box", "cd" * 16, "a.png")
        self.assertEqual(url, "/artifacts/box/" + ("cd" * 16) + "/a.png")


class CancelTests(unittest.TestCase):
    def test_cancel_stops_before_the_next_model_call(self):
        cancel = threading.Event()
        session = Session(_id="cancel", history=[{"role": "user", "content": "go"}])
        calls = {"n": 0}

        def fake(messages, tools):
            calls["n"] += 1
            return _step("", [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "todo_list", "arguments": "{}"},
            }])

        def tool(*_args, **_kwargs):
            cancel.set()
            return "{}"

        with patch("agent.loop.iter_model", _script(fake)), \
                patch("agent.loop.call_tool", tool):
            from agent.loop import stream_agent
            events = list(stream_agent(session, cancel=cancel))
        self.assertEqual(calls["n"], 1)
        self.assertTrue(events[-1]["result"]["interrupted"])
        self.assertEqual(events[-1]["result"]["turn_exit_reason"], "cancelled")


async def _nap() -> None:
    await asyncio_sleep()


async def asyncio_sleep() -> None:
    import asyncio
    await asyncio.sleep(0.02)


async def _wait_run(client, run_id: str) -> dict:
    status = {}
    for _ in range(50):
        polled = await client.get(f"/api/v1/runs/{run_id}")
        status = await polled.json()
        if status.get("status") in ("completed", "failed", "cancelled", "incomplete"):
            return status
        await _nap()
    return status
