"""Pydantic models for API request and response validation."""

from __future__ import annotations

from agent.schemas.request import (
    ChatInput,
    CreateMcptokenInput,
    CreateMcpsServerInput,
    CreateSkillInput,
    CreateSessionInput,
    CreateUserInput,
    PatchSkillInput,
    PatchSessionInput,
    PromoteSkillInput,
    ResponseInput,
    RunInput,
    WsTurnMessage,
    WsClarifyMessage,
    WsOauthMessage,
    WsStopMessage,
    WsMessage,
    ListSessionsQuery,
)
from agent.schemas.response import (
    SessionInfo,
    ChatTurnResult,
    RunInfo,
    ResponseInfo,
    SkillInfo,
    UserInfo,
    KeyInfo,
    McptokenInfo,
    McpsServerInfo,
    MCPConfig,
)

__all__ = [
    # Requests
    "ChatInput",
    "CreateMcptokenInput",
    "CreateMcpsServerInput",
    "CreateSkillInput",
    "CreateSessionInput",
    "CreateUserInput",
    "PatchSkillInput",
    "PatchSessionInput",
    "PromoteSkillInput",
    "ResponseInput",
    "RunInput",
    "WsTurnMessage",
    "WsClarifyMessage",
    "WsOauthMessage",
    "WsStopMessage",
    "WsMessage",
    "ListSessionsQuery",
    # Responses
    "SessionInfo",
    "ChatTurnResult",
    "RunInfo",
    "ResponseInfo",
    "SkillInfo",
    "UserInfo",
    "KeyInfo",
    "McptokenInfo",
    "McpsServerInfo",
    "MCPConfig",
]
