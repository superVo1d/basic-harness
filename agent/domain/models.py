"""Plain domain records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class User:
    """Base user model."""
    id: str
    login: str
    display_name: str = ""
    role: str = "user"
    is_default: bool = False
    created_at: datetime | None = None
    disabled_at: datetime | None = None


@dataclass(slots=True)
class ApiKey:
    """User specific API-key."""
    id: str
    user_id: str
    key_hash: str
    prefix: str
    created_at: datetime | None = None
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None


@dataclass(slots=True)
class McpToken:
    """User's MCP specific token to MCP server."""
    id: str
    user_id: str
    server: str
    ciphertext: bytes
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(slots=True)
class McpServer:
    """User's MCP server."""
    id: str
    user_id: str
    name: str
    url: str
    enabled: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(slots=True)
class SessionRecord:
    """Agent session."""
    id: str
    user_id: str
    title: str | None = None
    parent_id: str | None = None
    role: str = "main"
    delegation_depth: int = 0
    goal: str | None = None
    mcp: list[str] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(slots=True)
class Message:
    """History message."""
    session_id: str
    seq: int
    role: str
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    tool_call_id: str | None = None
    skills_note: str | None = None
    created_at: datetime | None = None
