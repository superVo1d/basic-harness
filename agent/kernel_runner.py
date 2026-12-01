"""Kernel child. Executed as a script, never imported by the agent.

Talks newline-delimited JSON over the socket in RPC_ADDR. Cells share one
globals dict. `agent_tools.<name>(**kwargs)` asks the parent to run that tool.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import traceback
import types


def _send(sock, obj) -> None:
    sock.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))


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


def _connect():
    transport = os.environ.get("RPC_TRANSPORT", "tcp")
    addr = os.environ["RPC_ADDR"]
    if transport == "unix":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(addr)
        return sock
    host, port = addr.rsplit(":", 1)
    return socket.create_connection((host, int(port)))


def _install_tools(sock, reader) -> None:
    names = json.loads(os.environ.get("SANDBOX_TOOLS", "[]"))
    seq = {"n": 0}

    def call(name, kwargs):
        seq["n"] += 1
        call_id = f"t{seq['n']}"
        _send(sock, {"type": "tool_call", "id": call_id, "name": name, "args": kwargs})
        while True:
            msg = reader.recv()
            if msg is None:
                raise RuntimeError("kernel connection closed during tool call")
            if msg.get("type") == "tool_result" and msg.get("id") == call_id:
                raw = msg.get("result", "")
                try:
                    return json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    return {"result": raw}

    mod = types.ModuleType("agent_tools")
    mod.__doc__ = "Tools executed in the agent process. Each call returns a dict."
    for name in names:
        def make(tool_name):
            def fn(**kwargs):
                return call(tool_name, kwargs)
            fn.__name__ = tool_name
            return fn
        setattr(mod, name, make(name))
    sys.modules["agent_tools"] = mod


def _run(code, globals_):
    stdout, stderr = io.StringIO(), io.StringIO()
    status, tb, exit_code = "ok", "", 0
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compile(code, "<cell>", "exec"), globals_)
    except SystemExit as exc:
        status = "exit"
        exit_code = exc.code if isinstance(
            exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        status, tb, exit_code = "error", traceback.format_exc(), 1
    return {
        "status": status,
        "stdout": stdout.getvalue(),
        "stderr": stderr.getvalue(),
        "traceback": tb,
        "exit_code": exit_code,
    }


def main() -> None:
    sock = _connect()
    reader = _Reader(sock)
    token = os.environ.pop("RPC_TOKEN", "")
    os.environ.pop("RPC_ADDR", None)
    os.environ.pop("RPC_TRANSPORT", None)
    _send(sock, {"type": "ready", "token": token, "pid": os.getpid()})
    _install_tools(sock, reader)
    os.environ.pop("SANDBOX_TOOLS", None)
    globals_ = {"__name__": "__main__"}
    count = 0
    while True:
        msg = reader.recv()
        if msg is None or msg.get("type") == "shutdown":
            break
        if msg.get("type") != "run":
            continue
        count += 1
        payload = _run(msg.get("code") or "", globals_)
        payload["type"] = "cell_result"
        payload["id"] = msg.get("id")
        payload["execution_count"] = count
        _send(sock, payload)
    sock.close()


if __name__ == "__main__":
    main()
