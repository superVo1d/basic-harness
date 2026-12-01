"""Pydantic models for incoming request bodies and query parameters."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


# ── Chat turns ──────────────────────────────────────────────────────────

class ChatInput(BaseModel):
    """Body for /chat and /chat/stream endpoints."""

    input: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    instructions: Annotated[str, StringConstraints(max_length=10_000)] | None = None


# ── Background runs ─────────────────────────────────────────────────────

class QueuedInput(BaseModel):
    """A follow-up to append to the session when its turn starts."""

    input: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    instructions: Annotated[str, StringConstraints(max_length=10_000)] | None = None


class RunInput(QueuedInput):
    """Body for /runs POST."""

    session_id: str | None = None
    conversation_history: list[dict] | None = None


# ── Sessions ────────────────────────────────────────────────────────────

class ProfileSkill(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=128)
    origin: Literal["shared", "user"]


class ProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=200)
    instructions: str = Field(default="", max_length=10_000)
    mcp: list[Annotated[str, StringConstraints(min_length=1, max_length=128)]] = Field(
        default_factory=list, max_length=64,
    )
    skills: list[ProfileSkill] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def unique_resources(self):
        if len(set(self.mcp)) != len(self.mcp):
            raise ValueError("MCP names must be unique")
        if len({skill.name for skill in self.skills}) != len(self.skills):
            raise ValueError("Choose only one origin per skill name")
        return self


class CreateSessionInput(BaseModel):
    """Body for /sessions POST."""

    id: str | None = None
    title: Annotated[str, StringConstraints(
        max_length=200, strip_whitespace=True)] | None = None
    mcp: list[str] | None = None
    parent_id: str | None = None
    profile_id: str | None = None
    role: str = "main"
    delegation_depth: int = Field(ge=0, default=0)

    @field_validator("role")
    @classmethod
    def _role(cls, v: str) -> str:
        if v not in ("main", "subagent"):
            raise ValueError("role must be 'main' or 'subagent'")
        return v


class PatchSessionInput(BaseModel):
    """Body for /sessions/{id} PATCH — at least one field required."""

    title: Annotated[str, StringConstraints(
        max_length=200, strip_whitespace=True)] | None = None
    mcp: list[str] | None = None

    @field_validator("mcp")
    @classmethod
    def _mcp(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and not all(isinstance(item, str) for item in v):
            raise ValueError("mcp must be an array of server names")
        return v


# ── Responses API ───────────────────────────────────────────────────────

class ResponseInput(BaseModel):
    """Body for /responses POST."""

    input: str | list[dict] | None = None
    model: Annotated[str, StringConstraints(
        min_length=1, strip_whitespace=True)] | None = None
    previous_response_id: str | None = None
    store: bool = True
    stream: bool = False
    instructions: Annotated[str, StringConstraints(max_length=10_000)] | None = None


# ── Skills ──────────────────────────────────────────────────────────────

class CreateSkillInput(BaseModel):
    """Body for /skills POST."""

    name: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    content: Annotated[str, StringConstraints(min_length=1)]
    category: Annotated[str, StringConstraints(max_length=100)] = ""
    scope: str = "user"
    session_id: str | None = None

    @field_validator("scope")
    @classmethod
    def _scope(cls, v: str) -> str:
        if v not in ("user", "session"):
            raise ValueError("scope must be 'user' or 'session'")
        return v


class PatchSkillInput(BaseModel):
    """Body for /skills/{name} PATCH."""

    scope: str = ""
    session_id: str | None = None
    file_path: Annotated[str, StringConstraints(max_length=500)] = ""
    content: str | None = None
    old_string: str | None = None
    new_string: str | None = None

    @field_validator("scope")
    @classmethod
    def _scope(cls, v: str) -> str:
        if v not in ("", "user", "session"):
            raise ValueError("scope must be 'user', 'session', or empty")
        return v


class PromoteSkillInput(BaseModel):
    """Body for /skills/{name}/promote POST."""

    session_id: str
    replace: bool = False


# ── Users ───────────────────────────────────────────────────────────────

class CreateUserInput(BaseModel):
    """Body for /users POST."""

    login: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    role: str = "user"
    display_name: Annotated[str, StringConstraints(max_length=200)] | None = None

    @field_validator("role")
    @classmethod
    def _role(cls, v: str) -> str:
        if v not in ("user", "admin"):
            raise ValueError("role must be 'user' or 'admin'")
        return v


class CreateMcptokenInput(BaseModel):
    """Body for /users/{id}/mcp-tokens/{server} PUT."""

    token: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class CreateMcpsServerInput(BaseModel):
    """Body for /users/{id}/mcp-servers/{name} PUT."""

    url: Annotated[str, StringConstraints(min_length=1)]
    token: Annotated[str, StringConstraints(min_length=1)] | None = None
    enabled: bool = True


# ── WebSocket messages ──────────────────────────────────────────────────

class WsTurnMessage(BaseModel):
    """WebSocket message with type='turn'."""

    type: str = "turn"
    input: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    instructions: Annotated[str, StringConstraints(max_length=10_000)] | None = None


class WsClarifyMessage(BaseModel):
    """WebSocket message with type='clarify'."""

    type: str = "clarify"
    reply: dict


class WsStopMessage(BaseModel):
    """WebSocket message with type='stop'."""

    type: str = "stop"


class WsOauthMessage(BaseModel):
    """WebSocket message with type='oauth'."""

    type: str = "oauth"
    state: Annotated[str, StringConstraints(min_length=1)]
    code: str = ""
    error: str = ""


WsMessage = WsTurnMessage | WsClarifyMessage | WsStopMessage | WsOauthMessage


# ── Query parameters ────────────────────────────────────────────────────

class ListSessionsQuery(BaseModel):
    """Query params for /sessions GET."""

    limit: int | None = Field(default=50, ge=0, le=200)
    offset: int | None = Field(default=0, ge=0, le=100_000)
    include_children: bool = False
