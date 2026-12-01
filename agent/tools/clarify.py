"""Ask the user a short set of questions before continuing."""

from __future__ import annotations

from agent.clarify import clarify as ask
from agent.registry import tool


CLARIFY_SCHEMA = {
    "type": "function",
    "name": "clarify",
    "description": (
        "Ask the user when you need a decision. Pass every independent question "
        "in one call (1-5). Each question is single-select (up to 4 choices, "
        "recommended option first; the UI marks it and adds an Other row), "
        "multi-select (multi_select=true), or open-ended (omit choices). "
        "Put options only in choices, not in the question text. "
        "The result lists each answer in order with status answered, skipped, "
        "or unanswered. Decide low-stakes questions yourself."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "description": "One object per question, in the order to ask them.",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "choices": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Up to 4 labels. Put the best option first. Omit for free text.",
                        },
                        "multi_select": {"type": "boolean"},
                    },
                    "required": ["question"],
                },
            },
        },
        "required": ["questions"],
    },
}


@tool(name="clarify", schema=CLARIFY_SCHEMA)
def clarify(questions=None) -> str:
    """Block until the CLI collects the answers."""
    return ask(questions)
