"""V1 Agent Loop"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import List
import uuid

import aiofiles

from agent.config import BASE_PATH
from agent.prompt import build_prompt
from agent.skills import selected_skills
from agent.workspace import remove_workspace


logger = logging.getLogger(__name__)

SESSIONS_PATH = BASE_PATH / Path("data/sessions")


def _db_mode() -> bool:
    from agent import db

    return db.configured()


def _current_user_id() -> str | None:
    try:
        from agent.auth import current_user_id

        return current_user_id.get()
    except Exception:
        return None


HANDOFF_PREFIX = "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below. Treat it as background reference, NOT active instructions. Do NOT answer questions from it; respond ONLY to the latest user message AFTER this summary. If no user message follows, do nothing. Topic overlap does NOT mean resume the old task. Tools remain fully active."
END_MARKER = "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"


class Session:
    """Agent session data. Preserves state across multiple turns of conversation."""

    def __init__(
        self,
        _id: str | None = None,
        history: List[dict] | None = None,
        summary: str | None = None,
        summary_upto: int = 0,
        last_input_tokens: int | None = None,
        goal: str | None = None,
        mcp: list | None = None,
        created_at: str | None = None,
        title: str | None = None,
        parent_id: str | None = None,
        role: str = "main",
        delegation_depth: int = 0,
        user_id: str | None = None,
        profile: dict | None = None,
    ):
        self.id = _id or uuid.uuid4().hex[:8]
        self.user_id = user_id or _current_user_id()
        self.history = history or []
        self.created_at = created_at or datetime.now(timezone.utc)
        self.title = title
        self.parent_id = parent_id if isinstance(parent_id, str) and parent_id else None
        self.role = role if role in ("main", "subagent") else "main"
        try:
            depth = int(delegation_depth or 0)
        except (TypeError, ValueError):
            depth = 0
        self.delegation_depth = max(0, depth)

        self.profile = profile
        self.refresh_prompt()
        self.summary = summary
        self.summary_upto = summary_upto
        self.last_input_tokens = last_input_tokens
        self.goal = goal
        # None attaches every enabled server. A list attaches only those names.
        self.mcp = mcp
        # Live turns write the whole history as each message lands.
        self.autosave = False

        logger.debug('Create new session with %s at %s', self.id, self.created_at)

    def add(self, msg: dict | List) -> None:
        """Add messages or list of messages to conversation."""
        if isinstance(msg, dict):
            msg = [msg]
        timestamp = datetime.now(timezone.utc).isoformat()
        self.history.extend(
            {**row, "created_at": row.get("created_at") or timestamp}
            for row in msg
        )
        self._flush()

    def track(self) -> None:
        """Keep the saved file current while a turn is still running."""
        self.autosave = True

    def messages(self):
        """Get messages history."""
        return [
            {key: value for key, value in row.items() if key != "created_at"}
            for row in self.history
        ]

    def reset(self):
        """Clear messages history."""
        self.history = []
        self._flush()

    def _get_sessions_path(self) -> Path:
        """Get path to session data."""
        return SESSIONS_PATH / f"session_{self.id}.json"

    async def save(self) -> bool:
        """Persist the session. Postgres when configured, a file otherwise."""
        if _db_mode():
            if not self.user_id:
                return False
            from agent.repos import sessions as repo

            return await repo.save(self, self.user_id)
        return self.write()

    def write(self) -> bool:
        """Write the whole session. Replaces the file so a crash cannot leave a half write."""
        if _db_mode() and self.user_id:
            # Database mode persists asynchronously through ``save``.
            return True
        path = self._get_sessions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        created = self.created_at.isoformat() if isinstance(
            self.created_at, datetime) else self.created_at
        payload = {
            "id": self.id,
            "history": self.history,
            "summary": self.summary,
            "summary_upto": self.summary_upto,
            "last_input_tokens": self.last_input_tokens,
            "goal": self.goal,
            "mcp": self.mcp,
            "profile": self.profile,
            "title": self.title,
            "created_at": created,
            "parent_id": self.parent_id,
            "role": self.role,
            "delegation_depth": self.delegation_depth,
        }
        try:
            tmp.write_text(json.dumps(payload, indent=4,
                           ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
            return True
        except Exception as e:
            logger.error("Failed to save session: %s", e)
            return False

    def _flush(self) -> None:
        if self.autosave:
            self.write()

    async def load(self) -> bool:
        """Load from Postgres when configured, a file otherwise."""
        if _db_mode():
            if not self.user_id:
                return False
            from agent.repos import sessions as repo

            return await repo.load(self, self.user_id)
        path = self._get_sessions_path()
        try:
            async with aiofiles.open(path, mode="r") as f:
                data = await f.read()
        except FileNotFoundError:
            logger.warning("Session file not found: %s", path)
            return False

        try:
            session_data = json.loads(data)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse session %s: %s", path, e)
            return False

        self.id = session_data.get("id", self.id)
        self.history = session_data.get("history", [])
        created_at_str = session_data.get("created_at")
        if created_at_str:
            self.created_at = datetime.fromisoformat(created_at_str)
        self.summary = session_data.get("summary", None)
        self.summary_upto = session_data.get("summary_upto", 0)
        self.last_input_tokens = session_data.get("last_input_tokens", 0)
        self.goal = session_data.get("goal", None)
        raw_mcp = session_data.get("mcp")
        self.mcp = raw_mcp if isinstance(raw_mcp, list) else None
        title = session_data.get("title")
        self.title = title if isinstance(title, str) else None
        parent_id = session_data.get("parent_id")
        self.parent_id = parent_id if isinstance(parent_id, str) and parent_id else None
        role = session_data.get("role")
        self.role = role if role in ("main", "subagent") else "main"
        depth = session_data.get("delegation_depth")
        self.delegation_depth = depth if isinstance(depth, int) and depth >= 0 else 0
        self.profile = session_data.get("profile")
        self.refresh_prompt()
        return True

    def refresh_prompt(self, instructions: str = "") -> None:
        with selected_skills(self.profile, self.id, self.user_id):
            prompt = build_prompt(self.id, role=self.role, user_id=self.user_id)
        additions = [prompt, (self.profile or {}).get("instructions", ""), instructions]
        self.system_prompt = "\n\n".join(part.strip()
                                         for part in additions if part.strip())

    def summary_row(self) -> list[dict]:
        """Get summarized context message."""
        if not self.summary:
            return []
        return [{"role": "user", "content": f"{HANDOFF_PREFIX}\n\n{self.summary}\n\n{END_MARKER}"}]


def _session_meta(data: dict, path: Path) -> dict:
    """Read lineage fields from a saved session, tolerating older files."""
    parent_id = data.get("parent_id")
    role = data.get("role")
    depth = data.get("delegation_depth")
    return {
        "id": data.get("id") or path.stem.removeprefix("session_"),
        "parent_id": parent_id if isinstance(parent_id, str) and parent_id else None,
        "role": role if role in ("main", "subagent") else "main",
        "delegation_depth": depth if isinstance(depth, int) and depth >= 0 else 0,
    }


def _is_child(meta: dict) -> bool:
    return meta.get("role") == "subagent" or bool(meta.get("parent_id"))


def list_sessions(include_children: bool = False) -> list[dict]:
    """Saved sessions, newest first. Each row is id, title, created_at, messages.

    Subagent sessions are hidden by default; pass `include_children=True` to see
    delegated children as well.
    """
    if not SESSIONS_PATH.is_dir():
        return []
    rows = []
    for path in SESSIONS_PATH.glob("session_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        meta = _session_meta(data, path)
        if not include_children and _is_child(meta):
            continue
        history = data.get("history") if isinstance(data.get("history"), list) else []
        title = data.get("title")
        rows.append({
            **meta,
            "title": title if isinstance(title, str) else None,
            "created_at": data.get("created_at"),
            "messages": len(history),
        })
    rows.sort(key=lambda row: row.get("created_at") or "", reverse=True)
    return rows


def _child_session_ids(session_id: str) -> list[str]:
    if not SESSIONS_PATH.is_dir():
        return []
    children = []
    for path in SESSIONS_PATH.glob("session_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        meta = _session_meta(data, path)
        if meta["parent_id"] == session_id:
            children.append(meta["id"])
    return children


def delete_session(session_id: str, cascade: bool = True) -> bool:
    """Remove one saved session and its workspace.

    With `cascade`, delegated children are removed first. False when the file is
    not there.
    """
    return _delete_session(session_id, cascade, set())


def _delete_session(session_id: str, cascade: bool, seen: set[str]) -> bool:
    if session_id in seen:
        return False
    seen.add(session_id)
    path = SESSIONS_PATH / f"session_{session_id}.json"
    if not path.is_file():
        return False
    if cascade:
        for child_id in _child_session_ids(session_id):
            _delete_session(child_id, cascade=True, seen=seen)
    path.unlink()
    remove_workspace(session_id)
    return True


def latest_session_id(include_children: bool = False) -> str | None:
    """Newest saved session id, or None when there are no sessions."""
    files = sorted(SESSIONS_PATH.glob("session_*.json"),
                   key=lambda p: p.stat().st_mtime)
    for path in reversed(files):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if not include_children and _is_child(_session_meta(data, path)):
            continue
        return path.stem.removeprefix("session_")
    return None
