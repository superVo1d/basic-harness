"""Quick smoke test for all Pydantic schemas."""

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
    ListSessionsQuery,
)


def test_chat_input():
    c = ChatInput.model_validate({"input": "hello"}, strict=False)
    assert c.input == "hello"
    assert c.instructions is None

    c2 = ChatInput.model_validate(
        {"input": "hi", "instructions": "be short"}, strict=False)
    assert c2.instructions == "be short"

    try:
        ChatInput.model_validate({"input": ""}, strict=False)
        assert False, "should have raised"
    except Exception:
        pass
    print("ChatInput OK")


def test_run_input():
    r = RunInput.model_validate(
        {"input": "run me", "session_id": "abc123"}, strict=False)
    assert r.input == "run me"
    assert r.session_id == "abc123"
    print("RunInput OK")


def test_session_inputs():
    s = CreateSessionInput.model_validate({"title": "My Session"}, strict=False)
    assert s.title == "My Session"
    assert s.role == "main"
    assert s.delegation_depth == 0

    ps = PatchSessionInput.model_validate({"title": "Renamed"}, strict=False)
    assert ps.title == "Renamed"
    assert ps.mcp is None

    try:
        CreateSessionInput.model_validate({"role": "invalid"}, strict=False)
        assert False, "should have raised"
    except Exception:
        pass
    print("Session inputs OK")


def test_response_input():
    resp = ResponseInput.model_validate(
        {"input": "test", "stream": True, "store": False}, strict=False)
    assert resp.input == "test"
    assert resp.stream is True
    assert resp.store is False
    print("ResponseInput OK")


def test_skill_inputs():
    sk = CreateSkillInput.model_validate(
        {"name": "my_skill", "content": "def foo(): pass"}, strict=False)
    assert sk.name == "my_skill"
    assert sk.scope == "user"

    psk = PatchSkillInput.model_validate({"content": "new content"}, strict=False)
    assert psk.content == "new content"

    pm = PromoteSkillInput.model_validate({"session_id": "sess_abc"}, strict=False)
    assert pm.session_id == "sess_abc"
    assert pm.replace is False

    try:
        CreateSkillInput.model_validate({"name": "x"}, strict=False)
        assert False, "should have raised"
    except Exception:
        pass
    print("Skill inputs OK")


def test_user_inputs():
    u = CreateUserInput.model_validate(
        {"login": "admin", "role": "admin"}, strict=False)
    assert u.login == "admin"
    assert u.role == "admin"

    try:
        CreateUserInput.model_validate({"login": "", "role": "admin"}, strict=False)
        assert False, "should have raised"
    except Exception:
        pass

    mt = CreateMcptokenInput.model_validate({"token": "secret123"}, strict=False)
    assert mt.token == "secret123"

    ms = CreateMcpsServerInput.model_validate(
        {"url": "http://localhost:8080", "token": "tok"}, strict=False)
    assert ms.url == "http://localhost:8080"
    assert ms.token == "tok"
    assert ms.enabled is True
    print("User inputs OK")


def test_ws_messages():
    wt = WsTurnMessage.model_validate({"input": "hello"}, strict=False)
    assert wt.type == "turn"
    assert wt.input == "hello"

    wc = WsClarifyMessage.model_validate({"reply": {"q1": "a1"}}, strict=False)
    assert wc.type == "clarify"
    assert wc.reply == {"q1": "a1"}

    ws = WsStopMessage.model_validate({}, strict=False)
    assert ws.type == "stop"

    wo = WsOauthMessage.model_validate(
        {"state": "xyz", "code": "auth_code"}, strict=False)
    assert wo.state == "xyz"
    assert wo.code == "auth_code"
    print("WS messages OK")


def test_query_params():
    qs = ListSessionsQuery.model_validate(
        {"limit": 10, "offset": 5, "include_children": True}, strict=False)
    assert qs.limit == 10
    assert qs.offset == 5
    assert qs.include_children is True

    qs2 = ListSessionsQuery.model_validate({}, strict=False)
    assert qs2.limit == 50
    assert qs2.offset == 0
    assert qs2.include_children is False
    print("Query params OK")


def test_mcp_config():
    from agent.schemas.response import MCPConfig

    c = MCPConfig.model_validate(
        {"type": "remote", "url": "http://localhost:8080", "enabled": True})
    assert c.type == "remote"
    assert c.url == "http://localhost:8080"
    assert c.enabled is True

    c2 = MCPConfig.model_validate({
        "type": "local",
        "command": ["python", "server.py"],
        "args": ["--port", "8080"],
        "shared": True,
        "enabled": False,
    })
    assert c2.type == "local"
    assert c2.command == ["python", "server.py"]
    assert c2.shared is True

    dump = c2.model_dump()
    assert dump["command"] == ["python", "server.py"]
    assert dump["shared"] is True

    c3 = MCPConfig.model_validate({})
    assert c3.type == "remote"
    assert c3.url is None
    assert c3.enabled is True
    print("MCPConfig OK")


if __name__ == "__main__":
    test_chat_input()
    test_run_input()
    test_session_inputs()
    test_response_input()
    test_skill_inputs()
    test_user_inputs()
    test_ws_messages()
    test_query_params()
    test_mcp_config()
    print("\nAll schema validations passed!")
