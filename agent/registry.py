"""Tool registry for the agent."""

from __future__ import annotations
from contextvars import copy_context
from dataclasses import dataclass
import inspect
import json
from typing import Callable, Optional
from functools import wraps
import threading

from agent.mcp import connected_names
from agent.utils import run_sync


@dataclass
class ToolEntry:
    """Tool entry in the registry."""
    name: str
    schema: dict
    handler: Callable[[dict], str]
    check_fn: Optional[Callable[[], bool]] = None


REGISTRY: dict[str, ToolEntry] = {}


def tool(
    fn: Callable[[dict], str] = None,
    *,
    name: str = None,
    schema: dict = None,
    check_fn: Optional[Callable[[], bool]] = None
):
    """Decorator to register a tool."""
    @wraps(fn)
    def wrapper(fn: Callable[[dict], str] = None):
        REGISTRY[name] = ToolEntry(
            name=name,
            schema=schema,
            handler=fn,
            check_fn=check_fn
        )
        return fn
    return wrapper


def tool_schemas() -> list[dict]:
    """Get schemas of all registered tools."""
    return [
        entry.schema for entry in REGISTRY.values()
        if not entry.check_fn or _available(entry)
    ]


def _available(entry: ToolEntry) -> bool:
    if entry.check_fn is None:
        return True
    try:
        return bool(entry.check_fn())
    except Exception:
        return False


def _missing_tool(name: str, ctx: Optional[dict]) -> str:
    session_id = (ctx or {}).get("session_id")
    names = connected_names(session_id if isinstance(session_id, str) else None)
    match = next((item for item in names if item.endswith(f"__{name}")), None)
    if match:
        return json.dumps({
            "error": f"unknown or unavailable tool: {name}. Call {match}.",
        }, ensure_ascii=False)
    return json.dumps({"error": f"unknown or unavailable tool: {name}"}, ensure_ascii=False)


def _with_cancel(fn, kwargs: dict, cancel: threading.Event | None):
    """Run a tool once, allowing the turn to abandon a blocked call."""
    def invoke():
        result = fn(**kwargs)
        return run_sync(result) if inspect.iscoroutine(result) else result

    if cancel is None:
        return invoke()
    cancelled = '{"error": "cancelled"}'
    if cancel.is_set():
        return cancelled

    context = copy_context()
    done = threading.Event()
    result = None
    exception = None

    def worker():
        nonlocal result, exception
        try:
            result = context.run(invoke)
        except BaseException as exc:
            exception = exc
        finally:
            done.set()

    threading.Thread(target=worker, name="agent-tool", daemon=True).start()
    while not done.wait(0.05):
        if cancel.is_set():
            return cancelled
    if cancel.is_set():
        return cancelled
    if exception is not None:
        raise exception
    return result


def call_tool(name: str, kwargs: dict, ctx: Optional[dict] = None,
              cancel: threading.Event | None = None) -> str:
    """Call a local or MCP tool with the turn context and cancellation signal."""
    if cancel is None and ctx is not None:
        cancel = ctx.get("cancel")
    if cancel is not None:
        ctx = {**(ctx or {}), "cancel": cancel}
    entry = REGISTRY.get(name)
    if entry is None or not _available(entry):
        from agent.mcp import call as mcp_call
        routed = _with_cancel(mcp_call, {
            "session_id": (ctx or {}).get("session_id"),
            "name": name, "arguments": kwargs or {}, "cancel": cancel,
        }, cancel)
        if routed is not None:
            return routed
        return _missing_tool(name, ctx)
    try:
        params = inspect.signature(entry.handler).parameters
        accepts_extra = any(p.kind is p.VAR_KEYWORD for p in params.values())
        call_kwargs = {
            k: v for k, v in (kwargs or {}).items()
            if accepts_extra or k in params
        }
        if "ctx" in params or accepts_extra:
            call_kwargs["ctx"] = ctx
        result = _with_cancel(entry.handler, call_kwargs, cancel)
    except Exception as e:
        return json.dumps({"error": f"Tool '{name}': {e}."}, ensure_ascii=False)
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
