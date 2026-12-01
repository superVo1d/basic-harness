"""Sandbox backends: argv construction and honest availability."""

from __future__ import annotations

import os
import shutil
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import sandbox


class BubblewrapCommandTests(unittest.TestCase):
    def test_argv_confines_and_hides(self):
        workspace = Path("/tmp/agent-ws")
        argv = sandbox.bubblewrap_command(workspace, "/tmp/agent-ws/.kernel/s")
        self.assertEqual(argv[0], "bwrap")
        self.assertIn("--unshare-net", argv)
        self.assertIn("--unshare-user", argv)
        # The host root is mounted read-only.
        self.assertEqual(argv[argv.index("--ro-bind") + 1], "/")
        # The workspace is the writable bind.
        self.assertEqual(argv[argv.index("--bind") + 1], str(workspace.resolve()))
        # The runner and the interpreter are the tail.
        self.assertEqual(argv[-1], str(sandbox.RUNNER))
        self.assertEqual(argv[-2], sys.executable)

    def test_workspace_under_a_hidden_root_is_reopened(self):
        workspace = sandbox.BASE_PATH / "data" / "workspaces" / "s1"
        argv = sandbox.bubblewrap_command(workspace, str(workspace / ".kernel" / "s"))
        self.assertIn(str((sandbox.BASE_PATH / "data").resolve()), argv)
        self.assertIn(str(workspace.resolve()), argv)

    def test_private_proc_only_when_the_probe_allows_it(self):
        argv = sandbox.bubblewrap_command(Path("/tmp/ws"), "/tmp/ws/.kernel/s")
        self.assertEqual("--proc" in argv, sandbox._bwrap_features()[1])

    def test_limits_prefix_with_prlimit(self):
        env = {"SANDBOX_MEMORY_MB": "256", "SANDBOX_CPU_SECONDS": "5"}
        with patch.dict(os.environ, env):
            argv = sandbox.bubblewrap_command(Path("/tmp/ws"), "/tmp/ws/.kernel/s")
        if shutil.which("prlimit"):
            self.assertEqual(argv[0], "prlimit")
            self.assertIn("--as", argv)
        self.assertIn("bwrap", argv)


class BackendTests(unittest.TestCase):
    def test_none_disables(self):
        with patch.dict(os.environ, {"SANDBOX_BACKEND": "none"}):
            self.assertEqual(sandbox.backend(), "")
            self.assertFalse(sandbox.available())

    @unittest.skipIf(sys.platform == "darwin", "seatbelt exists on macOS")
    def test_forced_seatbelt_off_macos_is_unavailable(self):
        with patch.dict(os.environ, {"SANDBOX_BACKEND": "seatbelt"}):
            self.assertEqual(sandbox.backend(), "")
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.kernel_command(Path("/tmp/ws"), "/tmp/ws/.kernel/s")


if __name__ == "__main__":
    unittest.main()
