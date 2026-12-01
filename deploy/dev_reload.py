"""Restart the development server when its bind-mounted source changes."""

import signal
import subprocess
import sys
import threading
from pathlib import Path


def sources() -> dict[Path, tuple[int, int]]:
    snapshot = {}
    for path in Path("/app/agent").rglob("*"):
        if path.suffix not in {".py", ".sql"}:
            continue
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        snapshot[path] = (info.st_mtime_ns, info.st_size)
    return snapshot


def main() -> None:
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    snapshot = sources()
    command = [sys.executable, "-m", "agent.server",
               "--host", "0.0.0.0", "--port", "8642"]

    while not stopping.is_set():
        with subprocess.Popen(command) as server:
            print(f"dev reload: started server pid={server.pid}", flush=True)
            try:
                while not stopping.wait(0.5):
                    current = sources()
                    if current != snapshot:
                        snapshot = current
                        print("dev reload: source changed", flush=True)
                        break
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()


if __name__ == "__main__":
    main()
