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


class Turn:
    """A cancellable turn. `cancel` is passed to the agent loop."""

    def __init__(self, session_id: str, cancel: threading.Event | None = None):
        self.session_id = session_id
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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turns: dict[str, Turn] = {}

    def start(self, session_id: str, cancel: threading.Event | None = None) -> Turn:
        """Register a new turn and cancel the previous one."""
        turn = Turn(session_id, cancel)
        with self._lock:
            previous = self._turns.get(session_id)
            self._turns[session_id] = turn
        if previous is not None and previous is not turn:
            previous.cancel.set()
        return turn

    def claim(self, session_id: str, cancel: threading.Event) -> tuple[Turn, bool]:
        """Claim an idle session or return the turn already occupying it."""
        with self._lock:
            current = self._turns.get(session_id)
            if current is not None:
                return current, False
            turn = Turn(session_id, cancel)
            self._turns[session_id] = turn
            return turn, True

    def finish(self, turn: Turn) -> None:
        """Remove `turn` if it is still the newest one."""
        with self._lock:
            if self._turns.get(turn.session_id) is turn:
                self._turns.pop(turn.session_id, None)
            turn.finish()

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
        with self._lock:
            turns = list(self._turns.values())
            self._turns.clear()
            for turn in turns:
                turn.cancel.set()
                turn.finish()


TURNS = TurnRegistry()
