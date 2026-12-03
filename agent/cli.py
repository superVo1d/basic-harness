#!/usr/bin/env python3

"""CLI entry point"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import sys
import threading
import time
from concurrent.futures import Future
from datetime import datetime

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style

from agent.clarify import OTHER_LABEL, OtherPick, interpret, reset_asker, set_asker
from agent.config import BASE_PATH
from agent.goal import apply_turn_goal
from agent.session import Session, latest_session_id
from agent.loop import stream_agent
from agent.logging_setup import configure_logging
from agent.turns import TURNS, TurnCapacity


_RULE_WIDTH = 40
_PROMPTS: PromptSession | None = None
_CLARIFY_BROKER: "_ClarifyBroker | None" = None
_TURN_CANCEL: contextvars.ContextVar = contextvars.ContextVar(
    "cli_turn_cancel", default=None,
)

_KEYS = KeyBindings()


@_KEYS.add('enter', eager=True)
def _submit(event):
    event.current_buffer.validate_and_handle()


@_KEYS.add('escape', 'enter', eager=True)
def _insert_line(event):
    event.current_buffer.insert_text('\n')


class _Ink:
    def __init__(self, color: bool):
        self.rst = '\x1b[0m' if color else ''
        self.bold = '\x1b[1m' if color else ''
        self.dim = '\x1b[2m' if color else ''
        self.red = '\x1b[38;2;239;83;80m' if color else ''
        self.accent = '\x1b[38;2;255;191;0m' if color else ''


def _ink() -> _Ink:
    return _Ink(sys.stdout.isatty())


def _rule(ink: _Ink) -> str:
    return f"{ink.accent}{'─' * _RULE_WIDTH}{ink.rst}"


def _note(text: str) -> None:
    ink = _ink()
    print(f'{ink.dim}{text}{ink.rst}', flush=True)


def _clock() -> str:
    now = datetime.now()
    if sys.platform == 'win32':
        return now.strftime('%I:%M %p')
    return now.strftime('%-I:%M %p')


def _echo_user(text: str) -> None:
    """Reprint a submitted line: gold bar, ❯ message, gold bar."""
    ink = _ink()
    lines = text.splitlines() or ['']
    print(flush=True)
    print(_rule(ink), flush=True)
    print(f'{ink.accent}{ink.bold}❯{ink.rst} {ink.bold}{lines[0]}{ink.rst}', flush=True)
    for line in lines[1:]:
        print(f'  {ink.bold}{line}{ink.rst}', flush=True)
    print(_rule(ink), flush=True)


def _tool_row(ink: _Ink, name: str, preview: str = '', error: str = '') -> str:
    if error:
        return f'{ink.red}✗{ink.rst} {ink.bold}{name}{ink.rst} {ink.dim}{error}{ink.rst}'
    detail = f' {preview}' if preview else ''
    return f'● {ink.bold}{name}{ink.rst}{detail}'


class _ClarifyBroker:
    """Hand a clarify call from the turn thread to the prompt loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()

    def ask(self, questions: list[dict], cancel=None) -> dict:
        reply: Future = Future()

        async def enqueue() -> None:
            await self.queue.put((questions, reply, cancel))

        try:
            asyncio.run_coroutine_threadsafe(enqueue(), self.loop)
        except RuntimeError:
            return {"answers": {}, "outcome": "cancelled", "notice": "prompt is closed"}
        deadline = time.monotonic() + 3600
        while True:
            try:
                return reply.result(timeout=0.25)
            except TimeoutError:
                if cancel is not None and cancel.is_set():
                    return {
                        "answers": {},
                        "outcome": "cancelled",
                        "notice": "turn interrupted",
                    }
                if time.monotonic() >= deadline:
                    return {
                        "answers": {},
                        "outcome": "cancelled",
                        "notice": "clarify timed out",
                    }


def _cli_asker(questions: list[dict]) -> dict:
    if not sys.stdin.isatty():
        return {"answers": {}, "outcome": "undelivered", "notice": "no terminal"}
    broker = _CLARIFY_BROKER
    if broker is not None:
        return broker.ask(questions, _TURN_CANCEL.get())
    return ask_clarify(questions)


def ask_clarify(questions: list[dict], read=input) -> dict:
    """Ask each question on the ❯ prompt. A number picks a row; Other asks for text."""
    answers: dict = {}
    total = len(questions)
    try:
        for index, item in enumerate(questions, 1):
            answers[item["qid"]] = _ask_one(index, total, item, read)
    except (KeyboardInterrupt, EOFError):
        print(flush=True)
        return {"answers": answers, "outcome": "cancelled"}
    return {"answers": answers, "outcome": "submitted"}


def _ask_one(index: int, total: int, item: dict, read) -> str | list | None:
    ink = _ink()
    choices = item.get("choices") or []
    print(flush=True)
    print(_rule(ink), flush=True)
    prefix = f"{index}/{total}  " if total > 1 else ""
    print(f"{ink.accent}?{ink.rst} {ink.bold}{prefix}{
          item['question']}{ink.rst}", flush=True)
    for number, choice in enumerate(choices, 1):
        print(f"  {ink.dim}{number}{ink.rst}  {choice}", flush=True)
    if choices:
        print(f"  {ink.dim}{len(choices) + 1}{ink.rst}  {OTHER_LABEL}", flush=True)
        hint = "номера через запятую" if item.get(
            "multi_select") else "номер или свой текст"
        print(f"{ink.dim}{hint}, пустая строка — пропустить{ink.rst}", flush=True)
    else:
        print(f"{ink.dim}пустая строка — пропустить{ink.rst}", flush=True)
    print(_rule(ink), flush=True)
    value = interpret(item, read(f"{ink.accent}{ink.bold}❯{ink.rst} "))
    other = isinstance(value, OtherPick) or (
        isinstance(value, tuple) and any(isinstance(part, OtherPick) for part in value)
    )
    if other:
        base = [] if isinstance(value, OtherPick) else list(value[0])
        typed = read(f"{ink.accent}{ink.bold}❯{ink.rst} ").strip()
        if isinstance(value, OtherPick):
            value = typed or None
        elif typed:
            value = [*base, typed]
        else:
            value = base or None
    if value not in (None, [], ""):
        shown = ", ".join(value) if isinstance(value, list) else value
        print(f"{ink.dim}→ {shown}{ink.rst}", flush=True)
    return value


def play(session, cancel=None) -> dict:
    """Stream one turn: a framed answer, a row per tool, then a quiet footer."""
    token = set_asker(_cli_asker)
    try:
        return _play(session, cancel)
    finally:
        reset_asker(token)


def _play(session, cancel=None) -> dict:
    started = time.monotonic()
    ink = _ink()
    opened = False
    open_line = False
    printed = False
    in_reasoning = False
    result = None

    def open_block() -> None:
        nonlocal opened
        if opened:
            return
        print(flush=True)
        print(_rule(ink), flush=True)
        opened = True

    def break_line() -> None:
        nonlocal open_line
        if open_line:
            print(flush=True)
            open_line = False

    for event in stream_agent(session, cancel=cancel):
        kind = event['kind']
        if kind == 'reasoning':
            text = event.get('text') or ''
            if not text:
                continue
            open_block()
            sys.stdout.write(f'{ink.dim}{text}{ink.rst}')
            sys.stdout.flush()
            printed = True
            in_reasoning = True
            open_line = not text.endswith('\n')
        elif kind == 'token':
            text = event['text']
            if not text:
                continue
            open_block()
            if in_reasoning:
                break_line()
                in_reasoning = False
            sys.stdout.write(text)
            sys.stdout.flush()
            printed = True
            open_line = not text.endswith('\n')
        elif kind == 'pause':
            break_line()
            print(flush=True)
        elif kind == 'tool' and event['phase'] == 'start':
            break_line()
            open_block()
            print(_tool_row(ink, event['name'], event.get('preview') or ''), flush=True)
            printed = True
        elif kind == 'tool' and event.get('error'):
            break_line()
            open_block()
            print(_tool_row(ink, event['name'], error=event['error']), flush=True)
        elif kind == 'done':
            result = event['result']

    if result is None:
        raise RuntimeError('agent stream ended without a result')
    if not printed:
        text = result['final_response'] or ''
        if text:
            open_block()
            sys.stdout.write(text)
            sys.stdout.flush()
            printed = True
            open_line = not text.endswith('\n')
    if result['failed'] and result.get('error'):
        break_line()
        open_block()
        print(f"{ink.red}{result['error']}{ink.rst}", flush=True)
    else:
        break_line()
    if opened:
        print(_rule(ink), flush=True)
    elapsed = time.monotonic() - started
    print(f'{ink.dim}─ {elapsed:.1f}s · {_clock()}{ink.rst}', flush=True)
    return result


def _prompts() -> PromptSession:
    global _PROMPTS
    if _PROMPTS is None:
        path = BASE_PATH / 'data' / 'cli_history'
        path.parent.mkdir(parents=True, exist_ok=True)
        _PROMPTS = PromptSession(
            history=FileHistory(str(path)),
            style=Style.from_dict({'prompt': 'fg:#ffbf00 bold'}),
            multiline=True,
            key_bindings=_KEYS,
            erase_when_done=True,
        )
    return _PROMPTS


def _continuation(width, line_number, is_soft_wrap):
    return [('class:prompt', '  ')]


async def read_message() -> str:
    """Read one message. Enter sends it; Alt+Enter inserts a line.

    The CLI already runs inside an event loop, so the prompt has to join that
    loop. The synchronous prompt starts a second one and raises.
    """
    if not sys.stdin.isatty():
        try:
            return input().strip()
        except EOFError:
            return 'exit'
        except KeyboardInterrupt:
            print(flush=True)
            return ''

    try:
        text = await _prompts().prompt_async(
            [('class:prompt', '❯ ')],
            prompt_continuation=_continuation,
        )
    except EOFError:
        return 'exit'
    except KeyboardInterrupt:
        print(flush=True)
        return ''
    text = (text or '').strip()
    if text and text.lower() not in ('exit', 'quit'):
        _echo_user(text)
    return text


class _TurnWorker:
    """Run one turn off the prompt loop so the next message can interrupt it."""

    def __init__(self, session: Session):
        self.session = session
        self.turn = TURNS.start(session.id)
        if self.turn is None:
            raise TurnCapacity()
        self.thread = threading.Thread(
            target=self._run,
            name=f"cli-turn-{session.id}",
            daemon=True,
        )

    @property
    def done(self) -> bool:
        return self.turn.done.is_set()

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.turn.cancel.set()

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    def _run(self) -> None:
        token = _TURN_CANCEL.set(self.turn.cancel)
        try:
            play(self.session, cancel=self.turn.cancel)
        except BaseException as exc:
            _note(f"turn failed: {exc}")
        finally:
            _TURN_CANCEL.reset(token)
            try:
                self.session.write()
            finally:
                TURNS.finish(self.turn)


def _safe_result(task: asyncio.Task) -> str:
    try:
        return task.result()
    except BaseException:
        return ""


async def _repl(session: Session) -> None:
    global _CLARIFY_BROKER
    loop = asyncio.get_running_loop()
    broker = _ClarifyBroker(loop)
    _CLARIFY_BROKER = broker
    worker: _TurnWorker | None = None
    prompt_task: asyncio.Task | None = None
    clarify_task: asyncio.Task | None = None

    async def handle_message(user_msg: str) -> bool:
        """Return True when the REPL should stop."""
        nonlocal worker
        if not user_msg:
            return False
        if user_msg.lower() in ('exit', 'quit'):
            return True
        if user_msg.lower() == '/new':
            if worker is not None and not worker.done:
                worker.cancel()
                await asyncio.to_thread(worker.join)
            session.reset()
            _note(f'session {session.id}')
            return False
        stored = apply_turn_goal(session, user_msg)
        if stored is None:
            _note('/goal <task>')
            return False
        if worker is not None and not worker.done:
            worker.cancel()
            _note('interrupting the running turn…')
            await asyncio.to_thread(worker.join)
        session.track()
        try:
            worker = _TurnWorker(session)
        except TurnCapacity:
            _note('too many turns are running')
            return False
        session.add({'role': 'user', 'content': stored})
        worker.start()
        if not sys.stdin.isatty():
            # Piped input stays sequential: each line waits for its turn.
            await asyncio.to_thread(worker.join)
        return False

    prompt_task = asyncio.create_task(read_message())
    clarify_task = asyncio.create_task(broker.queue.get())
    try:
        while True:
            done, _ = await asyncio.wait(
                {prompt_task, clarify_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            stop = False
            if prompt_task in done and clarify_task in done:
                # A typed message wins over a question that arrived at the same
                # moment: it interrupts the turn, so the question is dropped.
                stop = await handle_message(_safe_result(prompt_task))
                prompt_task = asyncio.create_task(read_message())
                clarify_task = asyncio.create_task(broker.queue.get())
            elif clarify_task in done:
                questions, reply, cancel = clarify_task.result()
                if cancel is not None and cancel.is_set():
                    # The turn that asked is gone. Keep the current prompt and
                    # wait for the next question.
                    clarify_task = asyncio.create_task(broker.queue.get())
                    continue
                if not prompt_task.done():
                    prompt_task.cancel()
                    try:
                        await prompt_task
                    except BaseException:
                        pass
                try:
                    answer = await asyncio.to_thread(ask_clarify, questions)
                except BaseException as exc:
                    answer = {
                        "answers": {},
                        "outcome": "cancelled",
                        "notice": str(exc),
                    }
                if not reply.done():
                    reply.set_result(answer)
                prompt_task = asyncio.create_task(read_message())
                clarify_task = asyncio.create_task(broker.queue.get())
            else:
                user_msg = _safe_result(prompt_task)
                stop = await handle_message(user_msg)
                prompt_task = asyncio.create_task(read_message())
            if stop:
                break
    finally:
        if worker is not None and not worker.done:
            worker.cancel()
            await asyncio.to_thread(worker.join)
        _CLARIFY_BROKER = None
        for task in (prompt_task, clarify_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass


async def main():
    """Run the terminal session."""
    configure_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument('--session_id', type=str,
                        help='Your session ID (optional flag)')
    args = parser.parse_args()

    session_id = args.session_id
    if session_id is None:
        session_id = latest_session_id()

    session = Session(_id=session_id)
    await session.load()
    _note(f'session {session.id}')

    if sys.stdin.isatty():
        # raw keeps the gold rules and the prompt glyph. Without it the
        # stdout proxy prints the escape bytes as "?".
        with patch_stdout(raw=True):
            await _repl(session)
    else:
        await _repl(session)


if __name__ == '__main__':
    asyncio.run(main())
