"""One persistent Python subprocess per session, with tool calls over RPC.

The child (`kernel_runner.py`) executes cells inside a seatbelt profile:
the session workspace, the Python runtime, and the RPC unix socket.
When cell code calls `agent_tools.<name>(...)`, the child sends `tool_call`
and blocks; this process runs the real tool and answers with `tool_result`.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from agent.registry import REGISTRY, call_tool
from agent.sandbox import SandboxUnavailable, kernel_command
from agent.workspace import workspace_path


logger = logging.getLogger(__name__)

IDLE_SECONDS = 1800
MAX_OUTPUT = 8000

# Tools a cell may call. execute_code is absent so a cell cannot spawn another kernel.
SANDBOX_ALLOWED = frozenset({
    "read_file", "write_file", "patch", "search_files",
    "web_search", "web_extract", "todo_list",
})

_SAFE_ENV_PREFIXES = (
    "PATH", "HOME", "USER", "LANG", "LC_", "TERM", "TMPDIR", "TMP", "TEMP",
    "SHELL", "VIRTUAL_ENV", "CONDA",
)
_SECRET_MARKERS = (
    "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH", "SESSION",
)

_kernels: dict[str, "Kernel"] = {}
_kernel_locks = tuple(threading.Lock() for _ in range(64))
_lost: set[str] = set()


def _secret(name: str) -> bool:
    upper = name.upper()
    return any(marker in upper for marker in _SECRET_MARKERS)


def scrub_env(source: dict[str, str]) -> dict[str, str]:
    """Whitelist prefixes, drop anything that looks like a secret."""
    env = {
        name: value
        for name, value in source.items()
        if not _secret(name) and name.startswith(_SAFE_ENV_PREFIXES)
    }
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def sandbox_tool_names() -> list[str]:
    """Allowed tools that are registered and currently available."""
    names = []
    for name in sorted(SANDBOX_ALLOWED):
        entry = REGISTRY.get(name)
        if entry is None:
            continue
        if entry.check_fn is not None:
            try:
                if not entry.check_fn():
                    continue
            except Exception:
                continue
        names.append(name)
    return names


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return f"{text[:half]}\n... [{len(text) - MAX_OUTPUT} chars omitted] ...\n{text[-half:]}"


class _Reader:
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    def recv(self):
        while b"\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        if not line.strip():
            return self.recv()
        return json.loads(line.decode("utf-8"))


def _send(sock, obj) -> None:
    sock.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))


def _listen(workspace: Path):
    """AF_UNIX only. A long workspace path gets a private short directory."""
    sock_dir = workspace / ".kernel"
    sock_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(sock_dir, 0o700)
    path = str(sock_dir / "s")
    if len(path) >= 100:
        sock_dir = Path(tempfile.mkdtemp(prefix="agent-kernel-"))
        os.chmod(sock_dir, 0o700)
        path = str(sock_dir / "s")
    elif os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    os.chmod(path, 0o600)
    server.listen(1)
    return server, "unix", path


def _kill(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


class Kernel:
    def __init__(self, session_id: str, proc, conn, reader, server, addr: str):
        self.session_id = session_id
        self.proc = proc
        self.conn = conn
        self.reader = reader
        self.server = server
        self.addr = addr
        self.last_used = time.monotonic()
        self.execution_count = 0

    @classmethod
    def start(cls, session_id: str) -> "Kernel":
        workspace = workspace_path(session_id)
        server, transport, addr = _listen(workspace)
        server.settimeout(10)
        token = secrets.token_hex(16)
        scratch = workspace / ".tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        env = scrub_env(dict(os.environ))
        env["HOME"] = str(workspace)
        env["TMPDIR"] = str(scratch)
        env["PYTHONNOUSERSITE"] = "1"
        env["RPC_TRANSPORT"] = transport
        env["RPC_ADDR"] = addr
        env["RPC_TOKEN"] = token
        env["SANDBOX_TOOLS"] = json.dumps(sandbox_tool_names())
        proc = subprocess.Popen(
            kernel_command(workspace, addr),
            cwd=str(workspace),
            env=env,
            start_new_session=True,
        )
        conn = None
        try:
            conn, _ = server.accept()
            conn.settimeout(10)
            reader = _Reader(conn)
            hello = reader.recv()
        except Exception:
            _kill(proc)
            if conn is not None:
                conn.close()
            server.close()
            raise
        if not hello or hello.get("type") != "ready" or hello.get("token") != token:
            _kill(proc)
            conn.close()
            server.close()
            raise RuntimeError("kernel failed the ready handshake")
        logger.info("kernel ready session=%s pid=%s", session_id, hello.get("pid"))
        return cls(session_id, proc, conn, reader, server, addr)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def idle(self) -> bool:
        return time.monotonic() - self.last_used > IDLE_SECONDS

    def close(self) -> None:
        try:
            self.conn.settimeout(0.2)
            _send(self.conn, {"type": "shutdown", "id": "stop"})
        except Exception:
            pass
        _kill(self.proc)
        for sock in (self.conn, self.server):
            try:
                sock.close()
            except Exception:
                pass
        if self.addr and os.path.exists(self.addr):
            try:
                os.unlink(self.addr)
            except OSError:
                pass
        parent = Path(self.addr).parent if self.addr else None
        if parent is not None and parent.name.startswith("agent-kernel-"):
            try:
                parent.rmdir()
            except OSError:
                pass

    def run_cell(self, code: str, ctx: dict, timeout: int,
                 cancel: threading.Event | None = None) -> dict:
        self.last_used = time.monotonic()
        self.execution_count += 1
        cell_id = f"c{self.execution_count}"
        allowed = set(sandbox_tool_names())
        _send(self.conn, {"type": "run", "id": cell_id, "code": code})
        deadline = time.monotonic() + max(1, timeout)
        while True:
            if cancel is not None and cancel.is_set():
                self.close()
                return _error("cancelled", state_reset=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                return _error("timeout", state_reset=True)
            self.conn.settimeout(min(remaining, 0.1)
                                 if cancel is not None else remaining)
            try:
                msg = self.reader.recv()
            except socket.timeout:
                continue
            if msg is None:
                self.close()
                return _error("kernel died", state_reset=True)
            if msg.get("type") == "tool_call":
                _send(self.conn, {
                    "type": "tool_result",
                    "id": msg.get("id"),
                    "result": _dispatch(msg.get("name") or "", msg.get("args"), ctx, allowed, cancel),
                })
                continue
            if msg.get("type") == "cell_result" and msg.get("id") == cell_id:
                self.last_used = time.monotonic()
                return {
                    "status": msg.get("status") or "error",
                    "stdout": _clip(msg.get("stdout") or ""),
                    "stderr": _clip(msg.get("stderr") or ""),
                    "traceback": _clip(msg.get("traceback") or ""),
                    "exit_code": msg.get("exit_code", 0),
                    "execution_count": msg.get("execution_count", self.execution_count),
                    "state_reset": False,
                }


def _dispatch(name: str, args, ctx: dict, allowed: set[str],
              cancel: threading.Event | None = None) -> str:
    if name not in allowed or not isinstance(args, dict):
        return json.dumps({"error": f"tool not available in kernel: {name}"}, ensure_ascii=False)
    logger.info("kernel tool %s", name)
    return call_tool(name, args, ctx, cancel=cancel)


def _error(message: str, *, state_reset: bool) -> dict:
    return {
        "status": "error",
        "error": message,
        "stdout": "",
        "stderr": "",
        "traceback": "",
        "exit_code": 1,
        "state_reset": state_reset,
    }


def run_code(session_id: str, code: str, *, timeout: int, reset: bool,
             ctx: dict, cancel: threading.Event | None = None) -> dict:
    """Run one cell. A dead, idle, or reset kernel is replaced first."""
    lock = _kernel_locks[hash(session_id) % len(_kernel_locks)]
    with lock:
        if cancel is not None and cancel.is_set():
            return _error("cancelled")
        return _run_code(session_id, code, timeout, reset, ctx, cancel)


def _run_code(session_id: str, code: str, timeout: int, reset: bool,
              ctx: dict, cancel: threading.Event | None) -> dict:
    kernel = _kernels.get(session_id)
    if kernel is not None and (reset or kernel.idle() or not kernel.alive()):
        kernel.close()
        _kernels.pop(session_id, None)
        _lost.add(session_id)
        kernel = None
    if kernel is None:
        try:
            kernel = Kernel.start(session_id)
        except SandboxUnavailable:
            logger.info("kernel unavailable session=%s", session_id)
            return _error(
                "code execution is unavailable in this environment",
                state_reset=session_id in _lost,
            )
        except Exception:
            logger.exception("kernel start failed")
            return _error(
                "code execution failed to start",
                state_reset=session_id in _lost,
            )
        _kernels[session_id] = kernel
    state_reset = session_id in _lost
    _lost.discard(session_id)
    result = kernel.run_cell(code, ctx, timeout, cancel)
    if result.get("state_reset"):
        _kernels.pop(session_id, None)
        _lost.add(session_id)
    else:
        result["state_reset"] = state_reset
    return result


def shutdown_session(session_id: str) -> None:
    kernel = _kernels.pop(session_id, None)
    if kernel is not None:
        kernel.close()
    _lost.discard(session_id)


def shutdown_all() -> None:
    for session_id in list(_kernels):
        shutdown_session(session_id)


atexit.register(shutdown_all)
