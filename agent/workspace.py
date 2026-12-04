"""Per-session workspace directory for code execution and artifacts."""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path
import re

from agent.config import BASE_PATH


_current_session: ContextVar[str] = ContextVar("current_session", default="default")


def set_current_session(session_id: str):
    """Bind the session whose workspace tools should use; returns a reset token."""
    return _current_session.set(session_id or "default")


def reset_current_session(token) -> None:
    _current_session.reset(token)


def workspace_path(session_id: str) -> Path:
    """Workspace dir for a given session (created on demand)."""
    path = BASE_PATH / "data" / "workspaces" / (session_id or "default")
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_root(session_id: str) -> Path:
    return BASE_PATH / "data" / "artifacts" / session_id


def remove_workspace(session_id: str) -> None:
    """Delete a session's workspace directory. A missing one is nothing to do."""
    import shutil

    path = BASE_PATH / "data" / "workspaces" / (session_id or "default")
    shutil.rmtree(path, ignore_errors=True)
    if re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        shutil.rmtree(artifact_root(session_id), ignore_errors=True)
        shutil.rmtree(
            BASE_PATH / "data" / "attachment-thumbs" / session_id, ignore_errors=True
        )


def current_session_id() -> str:
    """Session id bound for workspace tools on this turn."""
    return _current_session.get()


def workspace_dir() -> Path:
    """Current session's workspace (created on demand)."""
    return workspace_path(current_session_id())
