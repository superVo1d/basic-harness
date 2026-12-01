"""Helpers shared by more than one route module."""

from __future__ import annotations

from contextlib import aclosing
import json


from agent import db
from agent.config import BASE_PATH
from agent.repos import sessions as sessions_repo
from agent.http.common import error, events
from agent.routes.serializers import empty_result
from agent.routes.validators import check_id
from agent.session import Session, _current_user_id


RESPONSES_PATH = BASE_PATH / "data" / "responses"


async def stored(session_id: str):
    session_id, failure = check_id(session_id)
    if failure is not None:
        return None, failure
    session = Session(_id=session_id)
    if not await session.load():
        return None, error("Session not found", 404, code="session_not_found")
    return session, None


async def can_open(session_id: str) -> bool:
    if not db.configured():
        return True
    user_id = _current_user_id()
    return bool(user_id and await sessions_repo.can_open(session_id, user_id))


async def start_transcript(session: Session, text: str) -> bool:
    """Save the current input before starting inference."""
    session.add({"role": "user", "content": text})
    if not await session.save():
        return False
    session.track()
    return True


def apply_instructions(session: Session, instructions) -> None:
    if isinstance(instructions, str) and instructions.strip():
        session.refresh_prompt(instructions)


async def turn(session: Session, cancel=None):
    try:
        result = None
        async with aclosing(events(session, cancel)) as stream:
            async for event in stream:
                if event["kind"] == "done":
                    result = event["result"]
        if result is None:
            return None, error("agent stream ended without a result", 500)
        return result, None
    except Exception as exc:
        return None, error(str(exc), 500)


def write_response(record: dict) -> None:
    record = {**record, "_owner": _current_user_id()}
    RESPONSES_PATH.mkdir(parents=True, exist_ok=True)
    (RESPONSES_PATH / f"{record['id']}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read_response(response_id: str) -> dict | None:
    if not response_id or "/" in response_id or response_id.startswith("."):
        return None
    path = RESPONSES_PATH / f"{response_id}.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    owner = payload.pop("_owner", None)
    if db.configured() and (not owner or owner != _current_user_id()):
        return None
    return payload


def delete_response(response_id: str) -> bool:
    path = RESPONSES_PATH / f"{response_id}.json"
    if read_response(response_id) is None:
        return False
    path.unlink()
    return True


__all__ = [
    "RESPONSES_PATH",
    "apply_instructions",
    "delete_response",
    "empty_result",
    "read_response",
    "stored",
    "turn",
    "write_response",
]
