"""Pydantic models for outgoing API responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ── Sessions ────────────────────────────────────────────────────────────

class SessionInfo(BaseModel):
    """Shape returned by session CRUD endpoints."""

    id: str
    title: str | None = None
    created_at: str
    messages: int = 0
    goal: str | None = None
    mcp: list[str] | None = None
    parent_id: str | None = None
    role: str = "main"
    delegation_depth: int = 0


# ── Chat turns ──────────────────────────────────────────────────────────

class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatTurnResult(BaseModel):
    """Shape returned by /chat and /chat/stream."""

    session_id: str
    status: str  # "completed" | "failed" | "cancelled" | "incomplete"
    output: str = ""
    usage: UsageInfo = Field(default_factory=UsageInfo)
    duration_ms: int = 0
    rounds: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


# ── Background runs ─────────────────────────────────────────────────────

class RunInfo(BaseModel):
    """Shape returned by /runs GET and /runs/{id}/events."""

    object: str = "agent.run"
    run_id: str
    status: str  # "started" | "running" | "completed" | "failed" | "cancelled"
    session_id: str
    model: str
    created: int = 0
    output: str = ""
    usage: UsageInfo = Field(default_factory=UsageInfo)
    error: str | None = None


# ── Responses API ───────────────────────────────────────────────────────

class OutputItem(BaseModel):
    """One item inside a response's output array."""

    type: str  # "message" | "function_call" | "function_call_output"
    status: str = "completed"
    content: list[dict[str, Any]] | None = None
    name: str = ""
    arguments: str = ""
    call_id: str = ""
    output: str = ""


class ResponseInfo(BaseModel):
    """Shape returned by /responses GET and /responses POST (non-stream)."""

    id: str
    object: str = "response"
    created: int = 0
    status: str  # "completed" | "failed" | "cancelled" | "incomplete"
    session_id: str
    model: str = "agent"
    previous_response_id: str | None = None
    output: list[OutputItem] = Field(default_factory=list)
    usage: UsageInfo = Field(default_factory=UsageInfo)


# ── Skills ──────────────────────────────────────────────────────────────

class SkillInfo(BaseModel):
    """Shape returned by /skills endpoints."""

    name: str = ""
    origin: str = ""
    path: str = ""
    category: str = ""
    overrides_shared: bool = False


# ── Users ───────────────────────────────────────────────────────────────

class UserInfo(BaseModel):
    """Shape returned by /users endpoints."""

    id: str
    login: str
    display_name: str = ""
    role: str = "user"
    is_default: bool = False
    created_at: str = ""
    disabled_at: str | None = None


class KeyInfo(BaseModel):
    """Shape returned by /users/{id}/keys GET."""

    id: str
    prefix: str
    created_at: str = ""
    last_used_at: str | None = None


class McptokenInfo(BaseModel):
    """Shape returned by /users/{id}/mcp-tokens GET."""

    id: str
    server: str


class McpsServerInfo(BaseModel):
    """Shape returned by /users/{id}/mcp-servers GET."""

    name: str
    url: str
    enabled: bool = True


class MCPConfig(BaseModel):
    """One MCP server from the shared file catalog or a user's registry."""

    model_config = {"extra": "allow"}

    type: str = "remote"
    url: str | None = None
    enabled: bool = True
    origin: Literal["shared", "user"] = "shared"
    overrides_shared: bool = False


# ── Errors ──────────────────────────────────────────────────────────────

class ErrorDetail(BaseModel):
    """Standard error shape (mirrors aiohttp error() helper)."""

    message: str
    type: str = "invalid_request_error"
    code: str | None = None
