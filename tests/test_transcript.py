"""Chat Completions transcript and the Responses boundary. No network."""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

from agent.inference import (
    ModelResponse, _iter_response_events, from_responses, iter_model,
    to_responses_input, to_responses_tools,
)
from agent.goal import apply_turn_goal
from agent.loop import run_agent, stream_agent
from agent.session import Session
from agent.workspace import current_session_id, reset_current_session, set_current_session


def _script(fake):
    """Adapt a one-shot fake model to the token/response stream the loop reads."""
    def iter_model(messages, tools):
        response = fake(messages, tools)
        if response.output_text:
            yield ("token", response.output_text)
        yield ("response", response)
    return iter_model


def _step(text: str, tool_calls: list | None = None, input_tokens: int = 3) -> ModelResponse:
    message = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ModelResponse(
        output_text=text,
        message=message,
        usage={"input_tokens": input_tokens, "output_tokens": 1,
               "total_tokens": input_tokens + 1},
    )


class TranscriptTests(unittest.TestCase):
    def test_chat_tool_round_becomes_responses_items(self):
        items = to_responses_input([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
            {"role": "assistant", "content": "done"},
        ])
        self.assertEqual(items[0], {"role": "system", "content": "sys"})
        self.assertEqual(items[1], {"role": "user", "content": "hi"})
        self.assertEqual(items[2], {
            "type": "function_call", "call_id": "call_1", "name": "todo_list", "arguments": "{}",
        })
        self.assertEqual(items[3], {
            "type": "function_call_output", "call_id": "call_1", "output": "{}",
        })
        self.assertEqual(items[4], {"role": "assistant", "content": "done"})

    def test_chat_image_parts_become_responses_parts(self):
        items = to_responses_input([{
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaa"}},
            ],
        }])
        self.assertEqual(items, [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "what is this"},
                {"type": "input_image", "image_url": "data:image/png;base64,aaa"},
            ],
        }])

    def test_chat_shaped_tool_schema_is_flattened(self):
        tools = to_responses_tools([{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read",
                "parameters": {"type": "object", "properties": {}},
            },
        }])
        self.assertEqual(tools[0]["name"], "read_file")
        self.assertNotIn("function", tools[0])

    def test_responses_output_folds_into_one_assistant_message(self):
        response = type("Resp", (), {
            "output_text": "looking",
            "output": [type("Call", (), {
                "type": "function_call",
                "name": "read_file",
                "arguments": "{\"path\": \"a.txt\"}",
                "call_id": "call_9",
            })()],
            "usage": type("Usage", (), {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6})(),
        })()
        folded = from_responses(response)
        self.assertEqual(folded.output_text, "looking")
        self.assertEqual(folded.message["tool_calls"][0]["id"], "call_9")
        self.assertEqual(folded.message["tool_calls"][0]
                         ["function"]["name"], "read_file")
        self.assertEqual(folded.usage["input_tokens"], 4)


class LoopTranscriptTests(unittest.TestCase):
    def test_tool_round_is_stored_as_chat_messages(self):
        seen = []

        def fake_model(messages, tools):
            seen.append([dict(m) for m in messages])
            if len(seen) == 1:
                return _step("", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"},
                }])
            return _step("done", input_tokens=8)

        session = Session(_id="transcript-test")
        session.add({"role": "user", "content": "plan it"})
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.call_tool", return_value='{"todos": []}'):
            result = run_agent(session)

        self.assertEqual([m["role"] for m in session.history], [
                         "user", "assistant", "tool", "assistant"])
        self.assertEqual(session.history[2]["tool_call_id"], "call_1")
        self.assertIn("tool_calls", session.history[1])
        self.assertNotIn("type", session.history[1])
        tail = seen[1]
        self.assertEqual(tail[-2]["role"], "assistant")
        self.assertEqual(tail[-1]["role"], "tool")
        self.assertNotIn("function_call", {item.get("type")
                         for item in tail if isinstance(item, dict)})
        self.assertEqual(result["final_response"], "done")
        self.assertEqual(result["turn_exit_reason"], "stop")
        self.assertTrue(result["completed"])
        self.assertFalse(result["failed"])
        self.assertEqual([m["role"] for m in result["messages"]],
                         ["assistant", "tool", "assistant"])
        self.assertEqual(result["usage"]["input_tokens"], 11)
        self.assertEqual(result["session_id"], session.id)
        self.assertEqual(session.last_input_tokens, 8)
        self.assertGreaterEqual(result["duration_ms"], 0)
        self.assertEqual(
            [(row["input_tokens"], row["tools"]) for row in result["rounds"]],
            [(3, ["todo_list"]), (8, [])],
        )
        self.assertGreaterEqual(result["duration_ms"], sum(
            row["duration_ms"] for row in result["rounds"]))

    def test_reasoning_is_streamed_and_stays_out_of_the_answer(self):
        def events(messages, tools):
            yield ("reasoning", "think")
            yield ("response", _step("hi"))

        session = Session(_id="reasoning")
        session.add({"role": "user", "content": "hi"})
        seen = []
        with patch("agent.loop.iter_model", events):
            for event in stream_agent(session):
                seen.append(event)
        self.assertEqual(seen[0], {"kind": "reasoning", "text": "think"})
        self.assertEqual(seen[1], {"kind": "token", "text": "hi"})
        self.assertEqual(session.history[-1]["content"], "hi")
        self.assertEqual(seen[-1]["result"]["final_response"], "hi")

    def test_invalid_tool_arguments_stay_paired(self):
        def fake_model(messages, tools):
            if not any(m.get("role") == "tool" for m in messages):
                return _step("", [{
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{"},
                }])
            return _step("recovered")

        session = Session(_id="bad-args")
        session.add({"role": "user", "content": "go"})
        with patch("agent.loop.iter_model", _script(fake_model)):
            result = run_agent(session)

        tool_row = session.history[2]
        self.assertEqual(tool_row["role"], "tool")
        self.assertEqual(tool_row["tool_call_id"], "call_bad")
        self.assertIn("invalid arguments", tool_row["content"])
        self.assertEqual(result["final_response"], "recovered")

    def test_iteration_cap_is_partial(self):
        def fake_model(messages, tools):
            return _step("", [{
                "id": "call_loop",
                "type": "function",
                "function": {"name": "todo_list", "arguments": "{}"},
            }])

        session = Session(_id="capped")
        session.add({"role": "user", "content": "loop"})
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.call_tool", return_value="{}"), \
                patch("agent.loop.MAX_TURN_CALLS", 2):
            result = run_agent(session)

        self.assertFalse(result["completed"])
        self.assertTrue(result["partial"])
        self.assertEqual(result["turn_exit_reason"], "max_iterations_reached(2/2)")
        self.assertEqual(session.history[-1]["role"], "tool")

    def test_model_error_is_failed_and_keeps_prior_rows(self):
        def fake_model(messages, tools):
            if any(m.get("role") == "tool" for m in messages):
                raise ValueError("An error occurred: down")
            return _step("so far", [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "todo_list", "arguments": "{}"},
            }])

        session = Session(_id="down")
        session.add({"role": "user", "content": "go"})
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.call_tool", return_value="{}"):
            result = run_agent(session)

        self.assertTrue(result["failed"])
        self.assertFalse(result["completed"])
        self.assertEqual(result["turn_exit_reason"], "model_error")
        self.assertEqual(result["final_response"], "so far")
        self.assertEqual([m["role"] for m in session.history],
                         ["user", "assistant", "tool"])

    def test_goal_done_clears_the_goal(self):
        def fake_model(messages, tools):
            return _step("finished")

        session = Session(_id="goal")
        session.goal = "finish the list"
        session.add({"role": "user", "content": "finish the list"})
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.judge", return_value={"verdict": "done", "reason": "list is done"}):
            result = run_agent(session)

        self.assertIsNone(session.goal)
        self.assertEqual(result["turn_exit_reason"], "goal_done")
        self.assertTrue(result["completed"])
        self.assertEqual(result["final_response"], "finished")

    def test_a_plain_message_drops_the_goal(self):
        def fake_model(messages, tools):
            return _step("once")

        session = Session(_id="plain")
        session.goal = "keep going"
        stored = apply_turn_goal(session, "just answer")
        self.assertEqual(stored, "just answer")
        self.assertIsNone(session.goal)
        session.add({"role": "user", "content": stored})
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.judge") as judge:
            result = run_agent(session)
        judge.assert_not_called()
        self.assertEqual(result["final_response"], "once")
        self.assertEqual(result["turn_exit_reason"], "stop")

    def test_goal_command_is_the_only_way_to_set_one(self):
        session = Session(_id="cmd")
        session.goal = "old"
        self.assertIsNone(apply_turn_goal(session, "/goal"))
        self.assertEqual(session.goal, "old")
        self.assertEqual(apply_turn_goal(
            session, "/goal  finish the list"), "finish the list")
        self.assertEqual(session.goal, "finish the list")
        self.assertEqual(apply_turn_goal(session, "not /goalpost"), "not /goalpost")
        self.assertIsNone(session.goal)

    def test_short_delta_is_completed_from_the_final_text(self):
        def only_a_prefix(messages, tools):
            yield ("token", "hel")
            yield ("response", _step("hello"))

        session = Session(_id="suffix")
        session.add({"role": "user", "content": "hi"})
        with patch("agent.loop.iter_model", only_a_prefix):
            events = list(stream_agent(session))
        self.assertEqual([e["text"]
                         for e in events if e["kind"] == "token"], ["hel", "lo"])
        self.assertEqual(events[-1]["result"]["final_response"], "hello")

    def test_turn_restores_the_previous_workspace_session(self):
        def fake_model(messages, tools):
            return _step("done")

        session = Session(_id="child")
        session.add({"role": "user", "content": "hi"})
        token = set_current_session("parent")
        self.addCleanup(reset_current_session, token)
        with patch("agent.loop.iter_model", _script(fake_model)):
            run_agent(session)
        self.assertEqual(current_session_id(), "parent")

    def test_cancel_already_set_returns_cancelled(self):
        session = Session(_id="cancelled", history=[{"role": "user", "content": "go"}])
        cancel = threading.Event()
        cancel.set()
        result = run_agent(session, cancel=cancel)
        self.assertTrue(result["interrupted"])
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["turn_exit_reason"], "cancelled")

    def test_cancel_mid_stream_drops_the_rest_of_the_answer(self):
        consumed = []

        def stream(messages, tools):
            yield ("token", "hel")
            consumed.append("lo")
            yield ("token", "lo")
            consumed.append("response")
            yield ("response", _step("hello"))

        session = Session(_id="mid-stream", history=[{"role": "user", "content": "go"}])
        cancel = threading.Event()
        events = []
        with patch("agent.loop.iter_model", stream):
            for event in stream_agent(session, cancel=cancel):
                events.append(event)
                if event["kind"] == "token" and event["text"] == "hel":
                    cancel.set()
        result = events[-1]["result"]
        self.assertEqual(events[-1]["kind"], "done")
        self.assertEqual([e["text"] for e in events if e["kind"] == "token"], ["hel"])
        self.assertTrue(result["interrupted"])
        self.assertEqual(result["turn_exit_reason"], "cancelled")
        self.assertEqual(result["final_response"], "hel")
        self.assertEqual(consumed, [])

    def test_timeout_returns_and_sets_cancel(self):
        def slow_model(messages, tools):
            time.sleep(0.2)
            return _step("late")

        session = Session(_id="timeout", history=[{"role": "user", "content": "slow"}])
        cancel = threading.Event()
        started = time.monotonic()
        with patch("agent.loop.iter_model", _script(slow_model)):
            result = run_agent(session, cancel=cancel, timeout=0.05)
        elapsed = time.monotonic() - started
        self.assertTrue(result["timed_out"])
        self.assertTrue(result["interrupted"])
        self.assertEqual(result["turn_exit_reason"], "timeout")
        self.assertIn("timed out", result["error"])
        self.assertTrue(cancel.is_set())
        self.assertLess(elapsed, 1.0)
        time.sleep(0.25)
        self.assertEqual([row["role"] for row in session.history], ["user"])

    def test_tool_events_wrap_the_call(self):
        def fake_model(messages, tools):
            if not any(m.get("role") == "tool" for m in messages):
                return _step("", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{\"merge\": false}"},
                }])
            return _step("done")

        session = Session(_id="events")
        session.add({"role": "user", "content": "go"})
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.call_tool", return_value='{"error": "nope"}'):
            events = list(stream_agent(session))
        self.assertEqual(
            [(e["kind"], e.get("phase")) for e in events],
            [("tool", "start"), ("tool", "done"), ("token", None), ("done", None)],
        )
        self.assertEqual(events[0]["preview"], '{"merge": false}')
        self.assertEqual(events[1]["error"], "nope")

    def test_cancel_mid_batch_skips_the_remaining_tools(self):
        def fake_model(messages, tools):
            return _step("", [
                {"id": "call_1", "type": "function",
                 "function": {"name": "todo_list", "arguments": "{}"}},
                {"id": "call_2", "type": "function",
                 "function": {"name": "todo_list", "arguments": "{}"}},
            ])

        session = Session(_id="batch", history=[{"role": "user", "content": "go"}])
        cancel = threading.Event()
        calls = []

        def fake_tool(name, kwargs, ctx):
            calls.append(name)
            cancel.set()
            return '{"ok": true}'

        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.call_tool", fake_tool):
            result = run_agent(session, cancel=cancel)
        self.assertEqual(calls, ["todo_list"])
        self.assertTrue(result["interrupted"])
        self.assertEqual(result["turn_exit_reason"], "cancelled")
        tool_rows = [row for row in result["messages"] if row.get("role") == "tool"]
        calls_in_message = result["messages"][0]["tool_calls"]
        self.assertEqual(len(tool_rows), len(calls_in_message))


class StreamParseTests(unittest.TestCase):
    def test_deltas_fold_into_the_completed_response(self):
        final = type("Resp", (), {"output_text": "hello",
                     "output": [], "usage": None})()
        events = [
            type("Delta", (), {"type": "response.output_text.delta", "delta": "hel"})(),
            type("Delta", (), {"type": "response.output_text.delta", "delta": ""})(),
            type("Delta", (), {"type": "response.output_text.delta", "delta": "lo"})(),
            type("Done", (), {"type": "response.completed", "response": final})(),
        ]
        parsed = list(_iter_response_events(events))
        self.assertEqual(parsed[0], ("token", "hel"))
        self.assertEqual(parsed[1], ("token", "lo"))
        self.assertEqual(parsed[2][0], "response")
        self.assertEqual(parsed[2][1].output_text, "hello")

    def test_failed_event_raises(self):
        err = type("Err", (), {"message": "overloaded"})()
        failed = type("Resp", (), {"error": err})()
        events = [type("Fail", (), {"type": "response.failed", "response": failed})()]
        with self.assertRaises(ValueError):
            list(_iter_response_events(events))

    def test_agent_provider_sends_configured_sampling_and_keeps_zero_penalty(self):
        from agent.config import Settings
        from agent.inference import provider

        settings = Settings(
            openai_api_key="test",
            openai_base_url="http://localhost:1234/v1",
            agent_temperature=0.6,
            agent_top_p=0.95,
            agent_top_k=20,
            agent_presence_penalty=0.0,
            agent_repeat_penalty=1.0,
        )
        with patch("agent.inference.Settings", return_value=settings):
            options = provider()._kwargs([], [])
            vision_options = provider("vision")._kwargs([], [])

        self.assertEqual(options["temperature"], 0.6)
        self.assertEqual(options["top_p"], 0.95)
        self.assertEqual(options["presence_penalty"], 0.0)
        self.assertEqual(options["extra_body"], {"top_k": 20, "repeat_penalty": 1.0})
        self.assertEqual(vision_options, {"model": "vision", "messages": []})

    def test_stream_open_failure_falls_back_to_one_response(self):
        from agent.provider import OpenAIProvider

        folded = _step("hi")

        def create(**kwargs):
            raise RuntimeError("no stream")

        client = type("Client", (), {})()
        client.chat = type("Chat", (), {})()
        client.chat.completions = type(
            "Completions", (), {"create": staticmethod(create)})()
        route = OpenAIProvider(api_key="k", model="m", client=client)
        with patch.object(route, "complete", return_value=folded), \
                patch("agent.inference.provider", return_value=route):
            self.assertEqual(list(iter_model([], [])), [
                             ("token", "hi"), ("response", folded)])

    def test_chat_stream_assembles_a_tool_call(self):
        from types import SimpleNamespace

        from agent.provider import OpenAIProvider

        def chunk(content, tool_calls=None):
            delta = SimpleNamespace(content=content, tool_calls=tool_calls)
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)

        chunks = [
            chunk("ok"),
            chunk(None, [SimpleNamespace(
                index=0, id="call_1",
                function=SimpleNamespace(name="todo_list", arguments=""),
            )]),
            chunk(None, [SimpleNamespace(
                index=0, id=None,
                function=SimpleNamespace(name=None, arguments='{"merge":false}'),
            )]),
        ]
        sent = {}

        class Completions:
            def create(self, **kwargs):
                sent.update(kwargs)
                return iter(chunks)

        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        route = OpenAIProvider(
            api_key="k", model="deepseek/deepseek-v4.1-flash", client=client)
        events = list(route.stream(
            [{"role": "user", "content": "hi"}],
            [{"type": "function", "name": "todo_list", "parameters": {"type": "object"}}],
        ))
        self.assertEqual(events[0], ("token", "ok"))
        call = events[-1][1].message["tool_calls"][0]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(call["function"]["name"], "todo_list")
        self.assertEqual(call["function"]["arguments"], '{"merge":false}')
        self.assertEqual(sent["tools"][0]["function"]["name"], "todo_list")
        self.assertEqual(sent["model"], "deepseek/deepseek-v4.1-flash")

    def test_chat_stream_yields_reasoning_apart_from_the_answer(self):
        from types import SimpleNamespace

        from agent.provider import OpenAIProvider

        def chunk(**fields):
            delta = SimpleNamespace(**fields)
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)

        chunks = [
            chunk(content=None, reasoning="think ", reasoning_details=[SimpleNamespace(
                index=0, type="reasoning.text", text="think ",
            )]),
            chunk(content=None, reasoning="more", reasoning_details=[SimpleNamespace(
                index=0, type="reasoning.text", text="more",
            )]),
            chunk(content="answer", reasoning=None, reasoning_details=None),
        ]

        class Completions:
            def create(self, **kwargs):
                return iter(chunks)

        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        route = OpenAIProvider(api_key="k", model="m", client=client)
        events = list(route.stream([{"role": "user", "content": "hi"}], None))
        self.assertEqual(events[0], ("reasoning", "think "))
        self.assertEqual(events[1], ("reasoning", "more"))
        self.assertEqual(events[2], ("token", "answer"))
        message = events[-1][1].message
        self.assertEqual(message["content"], "answer")
        self.assertEqual(message["reasoning_content"], "think more")
        self.assertEqual(message["reasoning_details"][0]["text"], "think more")


class CliPromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_joins_the_running_loop(self):
        from unittest.mock import AsyncMock, Mock

        from agent.cli import read_message

        session = Mock()
        session.prompt_async = AsyncMock(return_value="hello")
        session.prompt = Mock(side_effect=RuntimeError(
            "asyncio.run() cannot be called from a running event loop"))
        with patch("agent.cli.sys.stdin.isatty", return_value=True), \
                patch("agent.cli._prompts", return_value=session):
            text = await read_message()
        self.assertEqual(text, "hello")
        session.prompt.assert_not_called()


class CliPlayTests(unittest.TestCase):
    def test_play_prints_tokens_and_a_tool_line(self):
        from io import StringIO
        from contextlib import redirect_stdout

        from agent.cli import play

        def fake_model(messages, tools):
            if not any(m.get("role") == "tool" for m in messages):
                return _step("looking", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"},
                }])
            return _step("done")

        session = Session(_id="play")
        session.add({"role": "user", "content": "go"})
        buf = StringIO()
        with patch("agent.loop.iter_model", _script(fake_model)), \
                patch("agent.loop.call_tool", return_value="{}"), \
                redirect_stdout(buf):
            result = play(session)
        out = buf.getvalue()
        self.assertIn("looking", out)
        self.assertIn("● todo_list", out)
        self.assertIn("done", out)
        self.assertIn("─" * 40, out)
        self.assertNotIn("Assistant:", out)
        self.assertEqual(result["final_response"], "done")
        self.assertNotIn("{}", out)

    def test_configure_logging_keeps_the_terminal_quiet(self):
        import logging
        from contextlib import redirect_stderr
        from io import StringIO

        from agent.logging_setup import configure_logging

        root = logging.getLogger()
        saved = list(root.handlers)
        level = root.level
        err = StringIO()
        try:
            with redirect_stderr(err):
                configure_logging()
                logging.getLogger("agent.cli").info("kernel ready session=test")
            self.assertNotIn("kernel ready", err.getvalue())
            self.assertFalse(
                any(type(h) is logging.StreamHandler for h in root.handlers))
            self.assertTrue(any(isinstance(h, logging.FileHandler)
                            for h in root.handlers))
        finally:
            for handler in list(root.handlers):
                if handler not in saved:
                    handler.close()
                    root.removeHandler(handler)
            root.setLevel(level)


if __name__ == "__main__":
    unittest.main()
