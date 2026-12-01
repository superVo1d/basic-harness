"""execute_code: a persistent Python subprocess for the session workspace.

The child is confined by the active sandbox backend (seatbelt on macOS,
bubblewrap on Linux) to the workspace plus the Python runtime. It has no IP
network. It may call a whitelist of agent tools over RPC.
"""

from __future__ import annotations

import json

from agent.kernel import run_code
from agent.registry import tool
from agent.sandbox import available as sandbox_available
from agent.workspace import reset_current_session, set_current_session


TIMEOUT = 30

EXECUTE_CODE_SCHEMA = {
    "type": "function",
    "name": "execute_code",
    "description": (
        "Run Python in the session workspace. Variables persist across calls in "
        "this session. Import tools and call them with keywords; each returns a dict, "
        "not a JSON string:\n"
        "    from agent_tools import read_file, write_file, patch, search_files, "
        "todo_list, web_search, web_extract\n"
        "web_search and web_extract are present only when configured. "
        "The cell can read and write only the session workspace and has no network: "
        "ssh, scp, and http from the cell fail. "
        "A file written here is a draft, not a delivered result. "
        "reset=true starts a fresh interpreter (variables are lost)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python source to execute."},
            "timeout": {
                "type": "integer",
                "default": TIMEOUT,
                "description": "Seconds before the run is killed.",
            },
            "reset": {
                "type": "boolean",
                "default": False,
                "description": "Restart the interpreter before running.",
            },
        },
        "required": ["code"],
    },
}


@tool(name="execute_code", schema=EXECUTE_CODE_SCHEMA, check_fn=sandbox_available)
def execute_code(code: str, timeout: int = TIMEOUT, reset: bool = False, ctx: dict | None = None) -> str:
    """Run a Python cell in the session kernel."""
    session_id = (ctx or {}).get("session_id") or "default"
    token = set_current_session(session_id)
    try:
        try:
            seconds = int(timeout)
        except (TypeError, ValueError):
            seconds = TIMEOUT
        result = run_code(
            session_id,
            code,
            timeout=seconds,
            reset=bool(reset),
            ctx={"session_id": session_id},
            cancel=(ctx or {}).get("cancel"),
        )
        return json.dumps(result, ensure_ascii=False)
    finally:
        reset_current_session(token)
