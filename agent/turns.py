"""Active turn registry.

One running turn per session. A newer message cancels the older turn instead of
waiting behind it. The registry is process-local and only carries the cancel
signal; persistence stays in `agent.session`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import threading
import time

from agent.config import Settings


class TurnCapacity(RuntimeError):
    """The process is already running as many turns as it allows."""


class Turn:
    """A cancellable turn. `cancel` is passed to the agent loop."""

    def __init__(
        self,
        session_id: str,
        cancel: threading.Event | None = None,
        *,
        child: bool = False,
    ):
        self.session_id = session_id
        self.child = child
        self.cancel = cancel or threading.Event()
        self.done = threading.Event()
        self._completion: Future[None] = Future()
        self.started = time.monotonic()

    def finish(self) -> None:
        self.done.set()
        if not self._completion.done():
            self._completion.set_result(None)

    def wait(self, timeout: float | None = None) -> bool:
        return self.done.wait(timeout)

    async def wait_async(self) -> None:
        await asyncio.shield(asyncio.wrap_future(self._completion))


class TurnRegistry:
    """Track the newest turn per session and cancel the previous one."""

    def __init__(self, max_turns: int | None = None, max_children: int | None = None) -> None:
        self._lock = threading.Lock()
        self._space = threading.Condition(self._lock)
        self._turns: dict[str, Turn] = {}
        self._max_turns = max_turns
        self._max_children = max_children

    def start(
        self,
        session_id: str,
        cancel: threading.Event | None = None,
        *,
        child: bool = False,
    ) -> Turn | None:
        """Register a new turn and cancel the previous one.

        ``None`` when a new session would pass the process cap. Replacing the
        turn already running for this session does not take another slot.
        """
        turn = Turn(session_id, cancel, child=child)
        with self._space:
            if session_id not in self._turns and not self._room(child):
                return None
            previous = self._turns.get(session_id)
            self._turns[session_id] = turn
            self._space.notify_all()
        if previous is not None and previous is not turn:
            previous.cancel.set()
        return turn

    def claim(self, session_id: str, cancel: threading.Event) -> tuple[Turn | None, bool]:
        """Claim an idle session, or return the turn already occupying it.

        ``(None, False)`` when the process cap is full. The caller keeps the
        request queued and waits.
        """
        with self._space:
            current = self._turns.get(session_id)
            if current is not None:
                return current, False
            if not self._room(False):
                return None, False
            turn = Turn(session_id, cancel)
            self._turns[session_id] = turn
            return turn, True

    def room(self, *, child: bool = False) -> bool:
        with self._space:
            return self._room(child)

    def wait_for_room(self, *, child: bool = False) -> None:
        """Block until a new turn of this kind would fit."""
        with self._space:
            while not self._room(child):
                self._space.wait()

    async def wait_for_room_async(self, *, child: bool = False) -> None:
        await asyncio.to_thread(self.wait_for_room, child=child)

    def finish(self, turn: Turn) -> None:
        """Remove `turn` if it is still the newest one."""
        with self._space:
            if self._turns.get(turn.session_id) is turn:
                self._turns.pop(turn.session_id, None)
            turn.finish()
            self._space.notify_all()

    def cancel_for(self, session_id: str) -> threading.Event | None:
        """The cancel event of the active turn, or None."""
        with self._lock:
            turn = self._turns.get(session_id)
        if turn is None or turn.done.is_set():
            return None
        return turn.cancel

    def interrupt(self, session_id: str) -> bool:
        """Cancel the active turn. True when one was running and not already cancelled."""
        event = self.cancel_for(session_id)
        if event is None or event.is_set():
            return False
        event.set()
        return True

    def active(self, session_id: str) -> bool:
        return self.cancel_for(session_id) is not None

    def wait(self, session_id: str, timeout: float | None = None) -> bool:
        with self._lock:
            turn = self._turns.get(session_id)
        if turn is None:
            return True
        return turn.wait(timeout)

    def clear(self) -> None:
        """Drop every tracked turn. Tests use this between cases."""
        with self._space:
            turns = list(self._turns.values())
            self._turns.clear()
            for turn in turns:
                turn.cancel.set()
                turn.finish()
            self._space.notify_all()

    def _room(self, child: bool) -> bool:
        """True when one more turn fits. The caller holds the lock."""
        max_turns, max_children = self._limits()
        if len(self._turns) >= max_turns:
            return False
        if child and sum(1 for turn in self._turns.values() if turn.child) >= max_children:
            return False
        return True

    def _limits(self) -> tuple[int, int]:
        settings = Settings()
        return (
            self._max_turns if self._max_turns is not None else settings.max_concurrent_turns,
            self._max_children
            if self._max_children is not None else settings.max_subagent_workers,
        )


TURNS = TurnRegistry()
