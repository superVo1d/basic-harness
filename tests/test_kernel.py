"""Persistent kernel: state survives cells, tools run over RPC, no network."""

from __future__ import annotations

import errno
import json
import os
import shutil
import unittest

import agent.tools  # noqa: F401  (registers tools)
from agent.kernel import _dispatch, shutdown_session
from agent.registry import tool_schemas
from agent.sandbox import available as sandbox_available
from agent.tools.code import execute_code
from agent.workspace import workspace_path


def _run(session_id: str, code: str, **kwargs) -> dict:
    raw = execute_code(code, ctx={"session_id": session_id}, **kwargs)
    return json.loads(raw)


class SandboxAvailabilityTests(unittest.TestCase):
    def test_execute_code_matches_sandbox_availability(self):
        names = {schema["name"] for schema in tool_schemas()}
        self.assertEqual("execute_code" in names, sandbox_available())

    @unittest.skipIf(sandbox_available(), "a sandbox is available on this platform")
    def test_missing_sandbox_reports_a_plain_error(self):
        out = _run("nosandbox", "print(1)")
        shutdown_session("nosandbox")
        self.assertEqual(out["status"], "error")
        self.assertEqual(
            out["error"], "code execution is unavailable in this environment")
        self.assertNotIn("sandbox-exec", out["error"])


@unittest.skipUnless(sandbox_available(), "no sandbox backend on this platform")
class KernelTests(unittest.TestCase):
    def setUp(self):
        self.session_id = f"k{id(self):x}"[-12:]

    def tearDown(self):
        shutdown_session(self.session_id)
        shutil.rmtree(workspace_path(self.session_id), ignore_errors=True)

    def test_variables_persist_across_cells(self):
        self.assertEqual(_run(self.session_id, "x = 41")["status"], "ok")
        result = _run(self.session_id, "print(x + 1)")
        self.assertEqual(result["status"], "ok")
        self.assertIn("42", result["stdout"])
        self.assertFalse(result["state_reset"])

    def test_tool_call_writes_a_workspace_file(self):
        result = _run(
            self.session_id,
            "from agent_tools import write_file\n"
            "print(write_file(path='a.txt', content='hi')['bytes'])",
        )
        self.assertEqual(result["status"], "ok", result.get("traceback"))
        self.assertIn("2", result["stdout"])
        text = (workspace_path(self.session_id) / "a.txt").read_text(encoding="utf-8")
        self.assertEqual(text, "hi")

    def test_cell_error_keeps_the_kernel(self):
        bad = _run(self.session_id, "1 / 0")
        self.assertEqual(bad["status"], "error")
        self.assertIn("ZeroDivisionError", bad["traceback"])
        ok = _run(self.session_id, "print('still')")
        self.assertEqual(ok["status"], "ok")
        self.assertIn("still", ok["stdout"])
        self.assertFalse(ok["state_reset"])

    def test_timeout_kills_the_kernel_and_the_next_cell_is_fresh(self):
        hung = _run(self.session_id, "while True:\n    pass", timeout=1)
        self.assertEqual(hung["status"], "error")
        self.assertTrue(hung["state_reset"])
        fresh = _run(self.session_id, "print('fresh')")
        self.assertEqual(fresh["status"], "ok", fresh.get("traceback"))
        self.assertIn("fresh", fresh["stdout"])
        self.assertTrue(fresh["state_reset"])

    def test_reset_drops_variables(self):
        self.assertEqual(_run(self.session_id, "x = 1")["status"], "ok")
        lost = _run(self.session_id, "print(x)", reset=True)
        self.assertEqual(lost["status"], "error")
        self.assertIn("NameError", lost["traceback"])
        self.assertTrue(lost["state_reset"])

    def test_child_env_has_no_secrets(self):
        os.environ["TAVILY_API_KEY"] = "supersecret"
        os.environ["LANG"] = "C.UTF-8"
        self.addCleanup(os.environ.pop, "TAVILY_API_KEY", None)
        result = _run(
            self.session_id,
            "import os\n"
            "print(os.environ.get('TAVILY_API_KEY'))\n"
            "print(os.environ.get('RPC_TOKEN'))\n"
            "print('LANG' in os.environ)",
        )
        self.assertEqual(result["status"], "ok", result.get("traceback"))
        lines = result["stdout"].splitlines()
        self.assertEqual(lines[0], "None")
        self.assertEqual(lines[1], "None")
        self.assertEqual(lines[2], "True")

    def test_cell_cannot_leave_the_workspace_or_open_a_socket(self):
        secret = workspace_path(self.session_id).parent / \
            f"secret-{self.session_id}.txt"
        secret.write_text("nope", encoding="utf-8")
        self.addCleanup(secret.unlink, missing_ok=True)
        home = str(workspace_path(self.session_id))
        result = _run(
            self.session_id,
            "import os, socket\n"
            "open('cell.txt', 'w').write('ok')\n"
            "print('file', open('cell.txt').read())\n"
            "print('home', os.environ.get('HOME'))\n"
            "try:\n"
            "    open('/etc/passwd').read(1)\n"
            "    print('passwd', 'ok')\n"
            "except OSError as exc:\n"
            "    print('passwd', exc.errno)\n"
            f"try:\n"
            f"    open({str(secret)!r}).read(1)\n"
            f"    print('secret', 'ok')\n"
            f"except OSError as exc:\n"
            f"    print('secret', exc.errno)\n"
            "sock = socket.socket()\n"
            "sock.settimeout(2)\n"
            "try:\n"
            "    sock.connect(('127.0.0.1', 9))\n"
            "    print('net', 'ok')\n"
            "except OSError as exc:\n"
            "    print('net', exc.errno)\n",
            timeout=8,
        )
        self.assertEqual(result["status"], "ok", result.get("traceback") or result)
        lines = dict(line.split(" ", 1) for line in result["stdout"].splitlines())
        denied = {errno.EPERM, errno.EACCES}
        self.assertEqual(lines["file"], "ok")
        self.assertEqual(lines["home"], home)
        self.assertIn(int(lines["passwd"]), denied)
        self.assertIn(int(lines["secret"]), denied)
        self.assertIn(int(lines["net"]), denied)

    def test_execute_code_is_not_importable(self):
        result = _run(self.session_id, "from agent_tools import execute_code")
        self.assertEqual(result["status"], "error")
        self.assertIn("ImportError", result["traceback"])

    def test_parent_rejects_a_tool_outside_the_whitelist(self):
        raw = _dispatch("execute_code", {"code": "print(1)"}, {}, set())
        self.assertIn("not available", raw)


if __name__ == "__main__":
    unittest.main()
