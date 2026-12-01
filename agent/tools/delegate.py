"""Delegate independent work to child sessions and collect their results."""

from __future__ import annotations

import asyncio

from pydantic import ValidationError

from agent.registry import tool
from agent.subagents import DelegationLimit, MAX_CHILDREN, SubagentTask, spawn
from agent.utils import run_sync


_TASK = {
    "type": "object",
    "properties": {
        "goal": {"type": "string", "description": "The child's deliverable."},
        "context": {"type": "string", "description": "Relevant facts and constraints."},
    },
    "required": ["goal"],
}

DELEGATE_SCHEMA = {
    "type": "function",
    "name": "delegate_task",
    "description": (
        "Run an independent task in a child agent and wait for its result. "
        "Use goal and context for one task or tasks for a parallel batch. "
        "Each child gets only the supplied task and context, with a separate "
        "workspace. Include all context it needs."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            **_TASK["properties"],
            "tasks": {"type": "array", "items": _TASK, "minItems": 1, "maxItems": MAX_CHILDREN},
        },
    },
}


@tool(name="delegate_task", schema=DELEGATE_SCHEMA)
def delegate_task(goal=None, context=None, tasks=None, ctx=None) -> dict:
    from agent.http.common import turn_event_emitter, turn_event_loop

    parent = (ctx or {}).get("session")
    if parent is None or parent.role != "main" or parent.delegation_depth:
        return {"error": "Delegation requires a main agent turn"}
    if tasks is not None and (goal is not None or context is not None):
        return {"error": "Provide goal/context or tasks"}
    if tasks is not None and (not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_CHILDREN):
        return {"error": f"Provide between 1 and {MAX_CHILDREN} tasks"}
    try:
        prompts = [
            SubagentTask.model_validate(task)
            for task in (tasks if tasks is not None else [{"goal": goal, "context": context or ""}])
        ]
    except ValidationError as exc:
        return {"error": exc.errors(include_input=False)[0]["msg"]}

    loop = turn_event_loop.get()
    emitter = turn_event_emitter.get()
    operation = _delegate(
        parent, prompts, ctx.get("cancel"), server=loop is not None,
        emitter=emitter, call_id=ctx.get("call_id"),
    )
    if loop is not None:
        return asyncio.run_coroutine_threadsafe(operation, loop).result()
    return run_sync(operation)


async def _delegate(parent, prompts, cancel, *, server: bool, emitter=None, call_id=None) -> dict:
    entries = []
    try:
        for prompt in prompts:
            if cancel is not None and cancel.is_set():
                break
            try:
                run, worker = await spawn(parent, prompt)
                entries.append((run, worker, prompt.goal))
                if emitter is not None:
                    emitter({
                        "kind": "subagent_started",
                        "call_id": call_id,
                        "session_id": run.session_id,
                        "title": prompt.goal,
                        "status": "running",
                    })
            except DelegationLimit as exc:
                entries.append(str(exc))

        pending = {entry[1] for entry in entries if not isinstance(entry, str)}
        while pending:
            if cancel is not None and cancel.is_set():
                return {"error": "cancelled", "results": [
                    _result(entry[0], entry[2]) for entry in entries
                    if not isinstance(entry, str)
                ]}
            _, pending = await asyncio.wait(pending, timeout=0.05)
        return {"results": [
            {"error": entry} if isinstance(entry, str) else _result(entry[0], entry[2])
            for entry in entries
        ]}
    finally:
        for entry in entries:
            if not isinstance(entry, str) and not entry[1].done():
                entry[0].cancel.set()
        if not server:
            from agent.routes.runs import RUNS

            await asyncio.gather(
                *(entry[1] for entry in entries if not isinstance(entry, str)),
                return_exceptions=True,
            )
            for entry in entries:
                if not isinstance(entry, str):
                    RUNS.pop(entry[0].id, None)


def _result(run, title: str) -> dict:
    result = {
        "session_id": run.session_id,
        "title": title,
        "run_id": run.id,
        "status": run.status,
        "output": run.output,
    }
    if run.error:
        result["error"] = run.error
    return result
