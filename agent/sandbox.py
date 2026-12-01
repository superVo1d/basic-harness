"""Confinement backends for the kernel child.

The child may read the Python runtime and read/write its session workspace.
IP networking is denied, so a cell cannot open SSH or any other socket off
this machine. The RPC socket is the one unix path still allowed.

``SANDBOX_BACKEND`` selects a backend (``auto`` by default):

* ``seatbelt``   — macOS ``sandbox-exec`` (deny-by-default profile);
* ``bubblewrap`` — Linux ``bwrap``, the same backend Hermes uses: a read-only
  host root, a writable workspace, private process and temp views, no network.

``available()`` is honest: a backend whose namespace probe fails is not
reported, so the model is never offered a tool that would only fail.
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys
from pathlib import Path

from agent.config import BASE_PATH, Settings

RUNNER = Path(__file__).with_name("kernel_runner.py")
_BACKENDS = ("seatbelt", "bubblewrap")


class SandboxUnavailable(RuntimeError):
    """No confinement backend exists on this host, so the kernel cannot start."""


def backend() -> str:
    """Name of the backend to use, or ``""`` when none can start here."""
    want = (Settings().sandbox_backend or "auto").strip().lower()
    if want == "none":
        return ""
    candidates = (want,) if want in _BACKENDS else _BACKENDS
    for name in candidates:
        if _ready(name):
            return name
    return ""


def available() -> bool:
    """True when a real sandbox backend exists here.

    The kernel is only offered to the model when this is true: advertising a
    tool that always fails is worse than not having it.
    """
    return bool(backend())


def _ready(name: str) -> bool:
    if name == "seatbelt":
        return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None
    if name == "bubblewrap":
        return (
            sys.platform.startswith("linux")
            and shutil.which("bwrap") is not None
            and _bwrap_features()[0]
        )
    return False


@functools.lru_cache(maxsize=1)
def _bwrap_features() -> tuple[bool, bool]:
    """(can sandbox, can mount a private /proc).

    A container that blocks bwrap reports no sandbox at all. Docker also blocks
    mounting a fresh procfs inside the user namespace, so the private /proc is
    used only where a probe confirms it works.
    """
    base = [
        "bwrap", "--unshare-user", "--unshare-pid", "--unshare-net",
        "--ro-bind", "/", "/", sys.executable, "-c", "",
    ]
    if not _try(base):
        return False, False
    proc = [
        "bwrap", "--unshare-user", "--unshare-pid",
        "--ro-bind", "/", "/", "--proc", "/proc", sys.executable, "-c", "",
    ]
    return True, _try(proc)


def _try(argv: list[str]) -> bool:
    try:
        done = subprocess.run(
            argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def kernel_command(workspace: Path, socket_path: str) -> list[str]:
    """argv for the kernel child, wrapped in the active sandbox."""
    name = backend()
    if name == "seatbelt":
        profile = seatbelt_profile(workspace, socket_path)
        return ["sandbox-exec", "-p", profile, sys.executable, str(RUNNER)]
    if name == "bubblewrap":
        return bubblewrap_command(workspace, socket_path)
    raise SandboxUnavailable("no sandbox backend on this host")


def bubblewrap_command(workspace: Path, socket_path: str) -> list[str]:
    """argv for the kernel child under bubblewrap.

    Read-only host root, writable workspace, private /tmp, no network. Mounted
    secrets and other sessions' data are replaced by empty tmpfs so a cell
    cannot read them.

    A private ``/proc`` is added only when the probe confirms it can be mounted:
    a container blocks it (``bwrap: Can't mount proc on /proc: Operation not
    permitted``), and the read-only host ``/proc`` is used instead.
    """
    workspace = workspace.resolve()
    sock = Path(socket_path).resolve()
    hidden = _hidden_dirs()
    argv = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-user", "--unshare-ipc", "--unshare-pid",
        "--unshare-net", "--unshare-uts",
        "--ro-bind", "/", "/",
        "--tmpfs", "/tmp",
        "--dev-bind", "/dev", "/dev",
    ]
    if _bwrap_features()[1]:
        argv += ["--proc", "/proc"]
    for path in hidden:
        argv += ["--tmpfs", str(path)]
    for path in _hidden_files():
        argv += ["--ro-bind", "/dev/null", str(path)]
    argv += _reopen_dirs(workspace, hidden)
    argv += ["--bind", str(workspace), str(workspace)]
    if not _inside(sock, workspace):
        argv += ["--bind", str(sock.parent), str(sock.parent)]
    argv += [
        "--chdir", str(workspace),
        "--setenv", "HOME", str(workspace),
        sys.executable, str(RUNNER),
    ]
    return _with_limits(argv)


def _hidden_dirs() -> list[Path]:
    """Directories a cell must not read: mounted secrets and other session data."""
    candidates = [
        Path(Settings().secrets_dir),
        BASE_PATH / "secrets",
        BASE_PATH / "data",
    ]
    out: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        if not path.is_dir():
            continue
        resolved = path.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        out.append(resolved)
    return out


def _hidden_files() -> list[Path]:
    """Files a cell must not read: the environment file that may hold secrets."""
    path = BASE_PATH / ".env"
    return [path.resolve()] if path.is_file() else []


def _reopen_dirs(workspace: Path, roots: list[Path]) -> list[str]:
    """Recreate the workspace's ancestors under each hidden tmpfs root."""
    out: list[str] = []
    for root in roots:
        try:
            rel = workspace.relative_to(root)
        except ValueError:
            continue
        parent = root
        for part in rel.parts[:-1]:
            parent = parent / part
            out += ["--dir", str(parent)]
    return out


def _with_limits(argv: list[str]) -> list[str]:
    """Prefix the sandbox with prlimit ceilings when configured and available."""
    settings = Settings()
    limits: list[str] = []
    if settings.sandbox_memory_mb > 0:
        limits += ["--as", str(settings.sandbox_memory_mb * 1024 * 1024)]
    if settings.sandbox_cpu_seconds > 0:
        limits += ["--cpu", str(settings.sandbox_cpu_seconds)]
    if not limits or shutil.which("prlimit") is None:
        return argv
    return ["prlimit", *limits, "--", *argv]


def seatbelt_profile(workspace: Path, socket_path: str) -> str:
    """Deny-by-default profile: workspace files, Python runtime, one unix socket."""
    workspace = workspace.resolve()
    socket = Path(socket_path)
    reads = _read_roots()
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec*)",
        "(allow process-fork)",
        "(allow signal)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow ipc-posix-shm)",
        "(allow system-socket)",
        "(allow file-map-executable)",
        # A blanket read is what lets Python's exec succeed. The home deny
        # below is last-match, so the runtime and this workspace are opened again.
        "(allow file-read*)",
        f"(deny file-read* (subpath {_quote(_home())}))",
        "(allow file-read*",
        f"    (subpath {_quote(workspace)}))",
        "(allow file-write*",
        f"    (subpath {_quote(workspace)}))",
        "(allow file-read*",
        f"    (literal {_quote(socket)}))",
        "(allow file-write*",
        f"    (literal {_quote(socket)}))",
        "(deny network*)",
        "(allow network-outbound",
        f"    (remote unix-socket (literal {_quote(socket)})))",
        "(allow network-bind",
        f"    (local unix-socket (literal {_quote(socket)})))",
        "(allow file-ioctl",
        '    (literal "/dev/null")',
        '    (literal "/dev/zero")',
        '    (literal "/dev/dtracehelper")',
        '    (literal "/dev/random")',
        '    (literal "/dev/urandom")',
        '    (literal "/dev/tty"))',
        "(allow file-read-data file-write-data",
        '    (literal "/dev/null")',
        '    (literal "/dev/zero")',
        '    (literal "/dev/dtracehelper")',
        '    (literal "/dev/random")',
        '    (literal "/dev/urandom")',
        '    (literal "/dev/tty"))',
    ]
    for root in reads:
        lines.append(f"(allow file-read* (subpath {_quote(root)}))")
    lines.append(f"(allow file-read* (literal {_quote(RUNNER.resolve())}))")
    # These denies sit after the blanket read and after the re-allows, so they
    # only bite paths that were not just reopened. /etc is not under $HOME.
    lines.append('(deny file-read* (subpath "/etc"))')
    lines.append('(deny file-read* (subpath "/private/etc"))')
    lines.append('(deny file-read* (subpath "/opt"))')
    lines.append('(deny file-read* (subpath "/tmp"))')
    lines.append('(deny file-read* (subpath "/private/tmp"))')
    if not _inside(socket, workspace):
        for directory in _ancestors(socket.parent):
            lines.append(f"(allow file-read-metadata (literal {_quote(directory)}))")
    return "\n".join(lines) + "\n"


def _runtime_root() -> Path:
    """Directory that holds this interpreter.

    uv keeps a small sibling next to the versioned prefix, and exec fails
    if that sibling is not readable. A prefix whose parent is `/` stays put.
    """
    base = Path(sys.base_prefix).resolve()
    parent = base.parent
    if parent.name == "python" and parent != Path("/"):
        return parent
    return base


def _home() -> Path:
    """The real user home. The child HOME is the workspace and is not this path."""
    return Path.home().resolve()


def _read_roots() -> list[Path]:
    """Python, the venv, and the system locations dyld needs. Not the repo, not $HOME."""
    found = [
        Path("/usr"),
        Path("/bin"),
        Path("/System"),
        Path("/Library"),
        Path("/private/var/db"),
        Path("/private/var/select"),
        _runtime_root(),
        Path(sys.prefix).resolve(),
    ]
    roots: list[Path] = []
    for path in found:
        if any(path == kept or kept in path.parents for kept in roots):
            continue
        roots = [kept for kept in roots if path not in kept.parents]
        roots.append(path)
    return roots


def _ancestors(path: Path) -> list[Path]:
    """Directories from `path` up to, but not including, the filesystem root."""
    chain = []
    cursor = path
    while cursor.parent != cursor:
        chain.append(cursor)
        cursor = cursor.parent
    return chain


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _quote(path: Path) -> str:
    text = str(path)
    if any(char in text for char in '"\\\n()'):
        raise RuntimeError(f"sandbox path cannot be quoted: {text}")
    return f'"{text}"'
