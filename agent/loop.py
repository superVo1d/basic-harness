"""V1 Agent Loop.

The stored transcript is Chat Completions (`user` / `assistant.tool_calls` / `tool`).
Responses items exist only inside `agent.inference`.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import logging
import threading
import time
from typing import List, TypedDict

from agent.clarify import bound_asker, reset_asker, set_asker
from agent.compression import compression_needed, maybe_compress
from agent.discovery import dispatch, shown_call, visible_tools
from agent.goal import continuation_message, judge
from agent.inference import iter_model
from agent.mcp import display_name
from agent.mcp import schemas_for as mcp_schemas
from agent.registry import call_tool, tool_schemas
from agent.session import Session
from agent.skills import selected_skills
from agent.skills_delta import note as skills_delta
from agent.skills_delta import snapshot as skills_snapshot
from agent.turns import TURNS
from agent.workspace import reset_current_session, set_current_session
import agent.tools  # noqa: F401  (импорт = регистрация)


logger = logging.getLogger(__name__)


MAX_TURN_CALLS = 50
SUBAGENT_MAX_TURN_CALLS = 12
SUBAGENT_DISABLED_TOOLS = frozenset({"delegate_task", "clarify"})


class LoopState(TypedDict):
    """Conversation Loop state."""
    history: List[dict]
    iter: int


class AgentResult(TypedDict):
    """What one `run_agent` call finished with. HTTP maps this; it does not re-read the session."""

    final_response: str
    messages: List[dict]
    completed: bool
    partial: bool
    failed: bool
    interrupted: bool
    timed_out: bool
    error: str | None
    turn_exit_reason: str
    usage: dict
    duration_ms: int
    rounds: List[dict]
    session_id: str


def build_turn_context(session: Session) -> LoopState:
    """Create loop state, get session, get history."""
    return {
        "history": [
            {"role": "system", "content": session.system_prompt},
            *(session.summary_row() if session.summary else []),
            *session.messages()[session.summary_upto:]
        ],
        "iter": 0
    }


def _run_conversation(session: Session, usage: dict, cancel=None, rounds: list | None = None) -> Iterator[dict]:
    """One user turn: model → tools → model, until the model stops calling tools.

    Yields `reasoning`, `token`, and `tool` events. The return value (via `yield from`) is the
    status dict, without `messages` / `usage` / `session_id`. `cancel` is a
    `threading.Event`; once set, the in-flight model stream is dropped at the next
    token and the remaining tool calls of the batch are skipped, so the turn ends
    without waiting for the round to finish.
    """
    if compression_needed(session):
        yield {"kind": "context_compacting"}
        yield {"kind": "context_compacted", "success": maybe_compress(session)}
    ctx = build_turn_context(session)
    skills_baseline = skills_snapshot(session.id, session.user_id)

    logger.info("— %s", _log_text(ctx["history"][-1].get("content")))

    final_response = ""
    if rounds is None:
        rounds = []

    is_child = session.role == "subagent"
    max_calls = SUBAGENT_MAX_TURN_CALLS if is_child else MAX_TURN_CALLS
    disabled = SUBAGENT_DISABLED_TOOLS if is_child else frozenset()
    if session.profile is not None:
        disabled = disabled | {"skill_manage"}
    while ctx["iter"] < max_calls:
        started = time.monotonic()
        if _stopped(cancel):
            return _status(
                final_response=final_response,
                completed=False,
                partial=bool(final_response),
                failed=False,
                interrupted=True,
                turn_exit_reason="cancelled",
            )
        response = None
        shown = ""
        stream = iter_model(
            messages=ctx["history"],
            tools=visible_tools(
                [schema for schema in tool_schemas()
                 if schema["name"] not in disabled],
                mcp_schemas(session),
            ),
        )
        try:
            for kind, payload in stream:
                if kind == "token":
                    shown += payload
                    yield {"kind": "token", "text": payload}
                elif kind == "reasoning":
                    yield {"kind": "reasoning", "text": payload}
                else:
                    response = payload
                if _stopped(cancel):
                    # A cancel/timeout arrived mid-answer: stop reading the model
                    # stream now instead of waiting for the whole round to finish.
                    # The chunk just read is kept so the partial answer survives.
                    break
        except Exception as e:
            logger.error("model call failed: %s", e)
            return _status(
                final_response=final_response,
                completed=False,
                partial=bool(final_response or shown),
                failed=True,
                turn_exit_reason="model_error",
                error=str(e),
            )
        finally:
            closer = getattr(stream, "close", None)
            if closer is not None:
                closer()

        if response is not None:
            text = response.output_text or ""
            if text.startswith(shown) and len(text) > len(shown):
                yield {"kind": "token", "text": text[len(shown):]}
            _accumulate(usage, response.usage)
            if response.usage.get("input_tokens"):
                session.last_input_tokens = response.usage["input_tokens"]
        else:
            text = shown

        if _stopped(cancel):
            # A cancel/timeout arrived while the model call was in flight. Do not
            # append the response or run its tool calls: the turn is abandoned.
            return _status(
                final_response=text or final_response,
                completed=False,
                partial=bool(text or final_response),
                failed=False,
                interrupted=True,
                turn_exit_reason="cancelled",
            )
        if response is None:
            return _status(
                final_response=final_response,
                completed=False,
                partial=bool(final_response or shown),
                failed=True,
                turn_exit_reason="model_error",
                error="model returned no response",
            )

        message = response.message
        tool_calls = list(message.get("tool_calls") or [])
        for index, tc in enumerate(tool_calls):
            if not tc.get("id"):
                tc["id"] = f"call_{ctx['iter']}_{index}"
        _append(session, ctx, message)
        ctx["iter"] += 1

        if text:
            logger.info("— %s", text)
            final_response = text

        if not tool_calls:
            rounds.append(_round(response.usage, [], started))
            return _status(
                final_response=final_response,
                completed=True,
                partial=False,
                failed=False,
                turn_exit_reason="stop",
            )

        tools = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments") or ""
            if _stopped(cancel):
                # Cancelled mid-batch: skip the remaining calls but still record a
                # tool reply for each, so the stored transcript stays valid.
                _append(session, ctx, {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": json.dumps({"error": "cancelled"}, ensure_ascii=False),
                })
                continue
            label, preview = shown_call(name, raw_args)
            title = display_name(session.id, label)
            if title:
                tools.append(title)
            logger.info("→ %s, %s", label, raw_args)
            yield {
                "kind": "tool",
                "phase": "start",
                "name": label,
                "title": title if title != label else "",
                "call_id": tc.get("id"),
                "preview": preview,
                "arguments": raw_args,
            }
            result = _invoke(name, raw_args, session, cancel, call_id=tc.get("id"))
            _append(session, ctx, {
                "role": "tool",
                "tool_call_id": tc.get("id"),
                "content": result,
            })
            done = {
                "kind": "tool",
                "phase": "done",
                "name": label,
                "title": title if title != label else "",
                "call_id": tc.get("id"),
                "result": result,
            }
            error = _tool_error(result)
            if error:
                done["error"] = error
            yield done
            logger.info("← %s", result)
        change, skills_baseline = skills_delta(
            session.id, skills_baseline, session.user_id
        )
        if change:
            # Live conversation only: the next turn rebuilds the prompt from disk.
            ctx["history"].append({"role": "user", "content": change})
        rounds.append(_round(response.usage, tools, started))

    return _status(
        final_response=final_response,
        completed=False,
        partial=True,
        failed=False,
        turn_exit_reason=f"max_iterations_reached({ctx['iter']}/{max_calls})",
    )


def stream_agent(session: Session, budget: int = 20, cancel=None) -> Iterator[dict]:
    """Yield the turn as it happens, then one `done` event with the `AgentResult`.

    When `cancel` is omitted, the active turn registered for this session is
    captured *now*, not when the generator first advances. That keeps a newer
    turn from replacing the event before the worker starts.
    """
    if cancel is None:
        cancel = TURNS.cancel_for(session.id)
    return _stream_agent_events(session, budget, cancel)


def _stream_agent_events(session: Session, budget: int, cancel) -> Iterator[dict]:
    asker = bound_asker(session.id) if session.role != "subagent" else None
    asker_token = set_asker(
        asker) if asker is not None or session.role == "subagent" else None
    session_token = set_current_session(session.id)
    try:
        with selected_skills(session.profile, session.id, session.user_id):
            yield from _stream_agent(session, budget, cancel)
    finally:
        reset_current_session(session_token)
        if asker_token is not None:
            reset_asker(asker_token)


def _stream_agent(session: Session, budget: int = 20, cancel=None) -> Iterator[dict]:
    """Yield the turn as it happens, then one `done` event with the `AgentResult`.

    `token` is a piece of assistant text. `tool` is `phase` `start` or `done`.
    `pause` is a line break before a goal continuation. `done` closes the turn.
    `cancel`, once set, drops the in-flight model stream and skips the remaining
    tool calls of the batch; the turn then ends as `cancelled`.
    """
    mark = len(session.history)
    started = time.monotonic()
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    rounds: list[dict] = []
    outcome = yield from _run_conversation(session, usage, cancel, rounds)
    if (session.role != "subagent" and session.goal
            and not outcome["failed"] and not outcome["interrupted"]):
        for _ in range(budget):
            if _stopped(cancel):
                outcome = _status(
                    final_response=outcome["final_response"],
                    completed=False,
                    partial=bool(outcome["final_response"]),
                    failed=False,
                    interrupted=True,
                    turn_exit_reason="cancelled",
                )
                break
            verdict = judge(session, outcome["final_response"])
            logger.info("judge: %s", verdict)
            if verdict["verdict"] != "continue":
                session.goal = None
                outcome = _status(
                    final_response=outcome["final_response"],
                    completed=True,
                    partial=False,
                    failed=False,
                    turn_exit_reason=f"goal_{verdict['verdict']}",
                )
                break
            session.add(continuation_message(session.goal))
            yield {"kind": "pause"}
            outcome = yield from _run_conversation(session, usage, cancel, rounds)
            if outcome["failed"] or outcome["interrupted"]:
                break
        else:
            outcome = _status(
                final_response=outcome["final_response"],
                completed=False,
                partial=True,
                failed=False,
                turn_exit_reason=f"goal_budget_exhausted({budget})",
            )
    yield {"kind": "done", "result": _finish(
        session, mark, usage, outcome, _elapsed_ms(started), rounds,
    )}


def run_agent(session: Session, budget: int = 20, cancel=None,
              timeout: float | None = None) -> AgentResult:
    """One turn; then, while a goal is active, keep going on the judge's verdict.

    `messages` is everything this call appended (assistant, tool, goal continuations),
    not the user row the caller already stored. Token and tool events are discarded;
    `stream_agent` is the live view of the same turn.

    `cancel` is a `threading.Event`-like object; once set, the in-flight model
    stream is dropped and the remaining tool calls of the batch are skipped. With
    `timeout`, the turn runs in a daemon thread. If the deadline expires, `cancel`
    is set and a timeout result is returned immediately. The worker may still be
    finishing the in-flight model call, so callers must treat the session as owned
    by the abandoned turn and never feed it back to the parent. The returned result
    never includes messages from the abandoned turn.
    """
    if timeout is None:
        return _run_agent_events(session, budget, cancel)
    return _run_agent_with_timeout(session, budget, cancel, timeout)


def _run_agent_events(session: Session, budget: int, cancel) -> AgentResult:
    result = None
    for event in stream_agent(session, budget, cancel):
        if event["kind"] == "done":
            result = event["result"]
    if result is None:
        raise RuntimeError("agent stream ended without a result")
    return result


def _run_agent_with_timeout(session: Session, budget: int, cancel,
                            timeout: float) -> AgentResult:
    try:
        seconds = max(0.0, float(timeout))
    except (TypeError, ValueError):
        raise ValueError("timeout must be a number of seconds")
    if cancel is None:
        cancel = threading.Event()
    if _stopped(cancel):
        return _timeout_result(session, "cancelled", timed_out=False)
    if seconds == 0:
        cancel.set()
        return _timeout_result(session, "timeout", seconds=seconds)

    box: dict = {}
    started = time.monotonic()

    def worker() -> None:
        try:
            box["result"] = _run_agent_events(session, budget, cancel)
        except BaseException as exc:  # surfaced to the caller below
            box["error"] = exc

    thread = threading.Thread(
        target=worker,
        name=f"agent-{session.id}",
        daemon=True,
    )
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        cancel.set()
        return _timeout_result(session, "timeout", _elapsed_ms(started), seconds)
    if "error" in box:
        raise box["error"]
    if "result" not in box:
        raise RuntimeError("agent thread ended without a result")
    return box["result"]


def _timeout_result(session: Session, reason: str, duration_ms: int = 0,
                    seconds: float | None = None, timed_out: bool = True) -> AgentResult:
    error = "agent turn cancelled"
    if timed_out:
        error = "agent turn timed out"
        if seconds is not None:
            error = f"agent turn timed out after {seconds:g}s"
    return {
        **_status(
            final_response="",
            completed=False,
            partial=False,
            failed=False,
            interrupted=True,
            timed_out=timed_out,
            turn_exit_reason=reason,
            error=error,
        ),
        "messages": [],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "duration_ms": duration_ms,
        "rounds": [],
        "session_id": session.id,
    }


def _finish(session: Session, mark: int, usage: dict, outcome: dict,
            duration_ms: int, rounds: list) -> AgentResult:
    return {
        **outcome,
        "messages": session.history[mark:],
        "usage": usage,
        "duration_ms": duration_ms,
        "rounds": rounds,
        "session_id": session.id,
    }


def _stopped(cancel) -> bool:
    return cancel is not None and cancel.is_set()


def _status(*, final_response: str, completed: bool, partial: bool, failed: bool,
            turn_exit_reason: str, error: str | None = None, interrupted: bool = False,
            timed_out: bool = False) -> dict:
    return {
        "final_response": final_response,
        "completed": completed,
        "partial": partial,
        "failed": failed,
        "interrupted": interrupted,
        "timed_out": timed_out,
        "error": error,
        "turn_exit_reason": turn_exit_reason,
    }


def _append(session: Session, ctx: LoopState, msg: dict) -> None:
    session.add(msg)
    ctx["history"].append(msg)


def _arg_preview(raw_args: str) -> str:
    text = " ".join((raw_args or "").split())
    if text in ("", "{}"):
        return ""
    if len(text) > 80:
        return text[:77] + "..."
    return text


def _tool_error(result: str) -> str | None:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not data.get("error"):
        return None
    text = str(data["error"])
    return text if len(text) <= 120 else text[:117] + "..."


def _invoke(name: str, raw_args: str, session: Session,
            cancel: threading.Event | None = None, *, call_id: str | None = None) -> str:
    if session.role == "subagent" and name in SUBAGENT_DISABLED_TOOLS:
        return json.dumps({"error": f"{name} is unavailable to subagents"})
    if session.profile is not None:
        if name == "skill_manage":
            return json.dumps({"error": "Profile sessions use read-only skills"})
        if "__" in name and name.split("__", 1)[0] not in session.profile["mcp"]:
            return json.dumps({"error": "MCP server is outside this session profile"})
    try:
        tool_kwargs = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"invalid arguments: {e}"}, ensure_ascii=False)
    if not isinstance(tool_kwargs, dict):
        return json.dumps({"error": "arguments must be a JSON object"}, ensure_ascii=False)
    bridged = dispatch(name, tool_kwargs, mcp_schemas(session), session.id, cancel)
    if bridged is not None:
        return bridged
    ctx = {"session_id": session.id, "user_id": session.user_id, "cancel": cancel}
    if name == "delegate_task":
        ctx["session"] = session
        ctx["call_id"] = call_id
    return call_tool(name, tool_kwargs, ctx)


def _round(usage: dict | None, tools: list[str], started: float) -> dict:
    """One model call: its tokens, the tools it ran, and how long that took."""
    usage = usage or {}
    incoming = int(usage.get("input_tokens") or 0)
    outgoing = int(usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or incoming + outgoing)
    return {
        "input_tokens": incoming,
        "output_tokens": outgoing,
        "total_tokens": total,
        "tools": list(tools),
        "duration_ms": _elapsed_ms(started),
    }


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _accumulate(bucket: dict, usage: dict | None) -> None:
    if not usage:
        return
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        bucket[key] = bucket.get(key, 0) + int(usage.get(key) or 0)


def _log_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        bits = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("text")
        ]
        return "\n".join(bits)
    return ""
