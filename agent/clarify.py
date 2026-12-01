"""Clarify: one call asks up to five questions, then returns the answers.

The CLI supplies the asker. Without one (the HTTP server, a pipe) the tool
reports that it cannot reach the user.
"""

from __future__ import annotations

import contextvars
import json


MAX_CHOICES = 4
MAX_QUESTIONS = 5
RECOMMENDED = "(Recommended)"
OTHER_LABEL = "Other"


class OtherPick:
    """The user chose the Other row and still has to type the text."""


_asker: contextvars.ContextVar = contextvars.ContextVar("clarify_asker", default=None)


def set_asker(asker):
    """Install the function a clarify call blocks on. Returns the reset token."""
    return _asker.set(asker)


def reset_asker(token) -> None:
    _asker.reset(token)


_bound: dict[str, object] = {}


def bind_asker(session_id: str, asker) -> None:
    """Asker for a session whose turn runs on another thread (the HTTP socket)."""
    if asker is None:
        _bound.pop(session_id, None)
        return
    _bound[session_id] = asker


def bound_asker(session_id: str):
    return _bound.get(session_id)


def clarify(questions) -> str:
    """Validate `questions` and block on the installed asker."""
    normalized, error = normalize(questions)
    if error:
        return json.dumps({"error": error}, ensure_ascii=False)
    asker = _asker.get()
    if asker is None:
        return json.dumps({
            "error": "clarify is not available in this context",
        }, ensure_ascii=False)
    try:
        reply = asker(normalized)
    except (KeyboardInterrupt, EOFError):
        reply = {"answers": {}, "outcome": "cancelled"}
    if not isinstance(reply, dict):
        return json.dumps({"error": "clarify asker returned no reply"}, ensure_ascii=False)
    return result(normalized, reply)


def normalize(questions) -> tuple[list[dict] | None, str | None]:
    """Turn the model payload into question rows, or an error string."""
    if isinstance(questions, str):
        try:
            questions = json.loads(questions)
        except json.JSONDecodeError:
            return None, "questions must be an array"
    if isinstance(questions, dict):
        questions = [questions]
    if not isinstance(questions, list) or not questions:
        return None, "questions must be a non-empty array"
    if len(questions) > MAX_QUESTIONS:
        return None, f"questions supports at most {MAX_QUESTIONS} items"
    rows = []
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            return None, f"questions[{index}] must be an object"
        text = str(item.get("question") or "").strip()
        if not text:
            return None, f"questions[{index}].question must be non-empty text"
        raw = item.get("choices")
        offered = None
        shown = None
        if raw is not None:
            if not isinstance(raw, list) or not all(isinstance(choice, str) for choice in raw):
                return None, f"questions[{index}].choices must be a list of strings"
            offered = [choice.strip() for choice in raw if choice.strip()][:MAX_CHOICES]
            if raw and not offered:
                return None, f"questions[{index}].choices are blank"
            shown = _mark_recommended(offered) if offered else None
            offered = offered or None
        rows.append({
            "qid": f"q{index}",
            "question": text,
            "choices": shown,
            "choices_offered": offered,
            "multi_select": bool(item.get("multi_select")) and bool(offered),
        })
    return rows, None


def interpret(item: dict, line: str) -> str | list | None | object:
    """Map one typed line to an answer.

    A number picks that row. The last row of a choice question is Other and
    returns the OTHER sentinel so the UI can ask for the text. Any other
    non-empty line is that free text. An empty line skips the question.
    """
    text = (line or "").strip()
    if not text:
        return None
    choices = item.get("choices_offered") or []
    if not choices:
        return text
    if item.get("multi_select"):
        return _interpret_multi(item, text)
    picked = _choice_index(text, len(choices) + 1)
    if picked is None:
        return _strip_recommended(text)
    if picked == len(choices):
        return OtherPick()
    return choices[picked]


def result(questions: list[dict], reply: dict) -> str:
    """Tool JSON. A picked label is stored without the Recommended suffix."""
    answers = reply.get("answers") if isinstance(reply.get("answers"), dict) else {}
    responses = []
    for item in questions:
        raw = answers.get(item["qid"], _MISSING)
        status, value = _status(raw, item["multi_select"])
        responses.append({
            "question": item["question"],
            "choices_offered": item["choices_offered"],
            "status": status,
            "user_response": value,
        })
    payload = {"responses": responses, "outcome": str(
        reply.get("outcome") or "submitted")}
    if reply.get("notice"):
        payload["notice"] = str(reply["notice"])
    return json.dumps(payload, ensure_ascii=False)


class _Missing:
    pass


_MISSING = _Missing()


def _status(raw, multi: bool) -> tuple[str, str | list | None]:
    if raw is _MISSING:
        return "unanswered", None
    if raw is None or raw == "":
        return "skipped", None
    if multi:
        values = raw if isinstance(raw, list) else [raw]
        cleaned = [_strip_recommended(item) for item in values if str(item).strip()]
        if not cleaned:
            return "skipped", None
        return "answered", cleaned
    text = _strip_recommended(raw)
    if not text:
        return "skipped", None
    return "answered", text


def _mark_recommended(choices: list[str]) -> list[str]:
    if len(choices) < 2:
        return list(choices)
    first = choices[0]
    if _strip_recommended(first) != first:
        return list(choices)
    return [f"{first} {RECOMMENDED}", *choices[1:]]


def _strip_recommended(text) -> str:
    value = str(text).strip()
    suffix = f" {RECOMMENDED}"
    if value.casefold().endswith(suffix.casefold()):
        return value[: -len(suffix)].strip()
    return value


def _choice_index(text: str, count: int) -> int | None:
    if not text.isdigit():
        return None
    number = int(text)
    if 1 <= number <= count:
        return number - 1
    return None


def _interpret_multi(item: dict, text: str) -> list | object:
    choices = item["choices_offered"]
    parts = [part.strip() for part in text.replace(",", " ").split() if part.strip()]
    if not parts or not all(part.isdigit() for part in parts):
        return [_strip_recommended(text)]
    picked = []
    want_other = False
    for part in parts:
        index = _choice_index(part, len(choices) + 1)
        if index is None:
            return [_strip_recommended(text)]
        if index == len(choices):
            want_other = True
            continue
        label = choices[index]
        if label not in picked:
            picked.append(label)
    if want_other:
        return (picked, OtherPick())
    return picked
