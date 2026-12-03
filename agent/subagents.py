"""Create bounded, isolated child turns using the background run lifecycle."""

from __future__ import annotations

from contextlib import contextmanager
import threading
import uuid

from pydantic import BaseModel, ConfigDict, Field

from agent.session import Session


MAX_CHILDREN = 3
_counts: dict[tuple[str | None, str], int] = {}
_guard = threading.Lock()
_deleting: set[tuple[str | None, str]] = set()


class DelegationLimit(ValueError):
    """The parent or its current child count does not allow more delegation."""


class SubagentTask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    goal: str = Field(min_length=1, max_length=10_000)
    context: str = Field(default="", max_length=30_000)

    def prompt(self) -> str:
        text = f"Delegated task:\n{self.goal}"
        if self.context:
            text += f"\n\nContext provided by the parent:\n{self.context}"
        return text


@contextmanager
def deleting_parent(user_id: str | None, session_id: str):
    """Keep cascade deletion and child creation from overlapping."""
    key = (user_id, session_id)
    with _guard:
        allowed = key not in _deleting and not _counts.get(key)
        if allowed:
            _deleting.add(key)
    try:
        yield allowed
    finally:
        if allowed:
            with _guard:
                _deleting.remove(key)


async def spawn(parent: Session, task: SubagentTask):
    """Persist a child and start its turn. Release the slot on completion."""
    from agent.routes.runs import start_run
    from agent.turns import TurnCapacity

    if parent.role != "main" or parent.delegation_depth:
        raise DelegationLimit("Subagents cannot delegate")
    key = (parent.user_id, parent.id)
    with _guard:
        if key in _deleting:
            raise DelegationLimit("Parent session is being deleted")
        if _counts.get(key, 0) >= MAX_CHILDREN:
            raise DelegationLimit(f"At most {MAX_CHILDREN} children can run per parent")
        _counts[key] = _counts.get(key, 0) + 1

    def release(_=None) -> None:
        with _guard:
            if _counts[key] == 1:
                del _counts[key]
            else:
                _counts[key] -= 1

    try:
        saved_parent = Session(_id=parent.id, user_id=parent.user_id)
        if not await saved_parent.load():
            raise DelegationLimit("Parent session no longer exists")
        child = Session(
            _id=uuid.uuid4().hex,
            title=task.goal[:200],
            parent_id=parent.id,
            role="subagent",
            delegation_depth=1,
            user_id=parent.user_id,
            mcp=saved_parent.mcp,
            profile=saved_parent.profile,
        )
        if not await child.save():
            raise RuntimeError("Could not save subagent session")
        run, worker = start_run(child.id, task.prompt(), existing=True, child=True)
    except TurnCapacity:
        release()
        raise DelegationLimit("Too many turns are running")
    except BaseException:
        release()
        raise
    worker.add_done_callback(release)
    return run, worker
