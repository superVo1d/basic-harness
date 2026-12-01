"""Clarify questions, and the CLI prompt that collects the answers."""

from __future__ import annotations

import json
import unittest

from agent.clarify import clarify, normalize, reset_asker, set_asker
from agent.cli import ask_clarify
from agent.loop import run_agent
from agent.session import Session
import agent.tools  # noqa: F401


def _step(text, tool_calls=None):
    from agent.inference import ModelResponse
    message = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ModelResponse(output_text=text, message=message, usage={
        "input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
    })


class ClarifyTests(unittest.TestCase):
    def test_without_an_asker_the_tool_explains(self):
        payload = json.loads(clarify([{"question": "Format?"}]))
        self.assertIn("not available", payload["error"])

    def test_first_choice_is_marked_and_the_label_stays_out_of_the_answer(self):
        def asker(questions):
            self.assertIn("(Recommended)", questions[0]["choices"][0])
            return {"answers": {"q0": "16:9 (Recommended)"}, "outcome": "submitted"}

        token = set_asker(asker)
        self.addCleanup(reset_asker, token)
        payload = json.loads(clarify([{
            "question": "Format?",
            "choices": ["16:9", "1:1"],
        }]))
        self.assertEqual(payload["outcome"], "submitted")
        self.assertEqual(payload["responses"][0]["user_response"], "16:9")
        self.assertEqual(payload["responses"][0]["choices_offered"], ["16:9", "1:1"])

    def test_prompt_picks_a_number_other_and_a_skip(self):
        questions, _ = normalize([
            {"question": "Format?", "choices": ["16:9", "1:1"]},
            {"question": "Notes?"},
            {"question": "Keep?", "choices": ["yes", "no"], "multi_select": True},
        ])
        lines = iter(["1", "", "1 3", "square"])

        def read(_prompt):
            return next(lines)

        reply = ask_clarify(questions, read)
        self.assertEqual(reply["outcome"], "submitted")
        self.assertEqual(reply["answers"]["q0"], "16:9")
        self.assertIsNone(reply["answers"]["q1"])
        self.assertEqual(reply["answers"]["q2"], ["yes", "square"])

    def test_ctrl_c_cancels_the_rest(self):
        questions, _ = normalize([
            {"question": "Format?", "choices": ["16:9", "1:1"]},
            {"question": "Again?"},
        ])

        def read(_prompt):
            raise KeyboardInterrupt

        reply = ask_clarify(questions, read)
        self.assertEqual(reply["outcome"], "cancelled")
        self.assertEqual(reply["answers"], {})

    def test_the_loop_returns_the_answer_to_the_model(self):
        from unittest.mock import patch

        session = Session(_id="clarify")
        session.add({"role": "user", "content": "pick"})

        def fake(messages, tools):
            if not any(message.get("role") == "tool" for message in messages):
                return _step("", [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "clarify",
                        "arguments": json.dumps({"questions": [{
                            "question": "Format?",
                            "choices": ["16:9", "1:1"],
                        }]}),
                    },
                }])
            return _step("using 16:9")

        def script(messages, tools):
            response = fake(messages, tools)
            if response.output_text:
                yield ("token", response.output_text)
            yield ("response", response)

        token = set_asker(lambda questions: {
            "answers": {"q0": questions[0]["choices_offered"][0]},
            "outcome": "submitted",
        })
        self.addCleanup(reset_asker, token)
        with patch("agent.loop.iter_model", script):
            result = run_agent(session)
        self.assertEqual(result["final_response"], "using 16:9")
        tool_rows = [
            message for message in session.history if message.get("role") == "tool"]
        self.assertIn("16:9", tool_rows[0]["content"])
