"""Publish snapshots of session files for later download."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import uuid
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

from agent.config import Settings
from agent.workspace import artifact_root, workspace_path


@contextmanager
def _open_source(root: Path, path: Path):
    """Open a workspace file without following symlinks in any component."""
    with ExitStack() as stack:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, directory)
        for part in path.parts[:-1]:
            directory = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            stack.callback(os.close, directory)
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError("Artifact source must be a regular file")
            yield source


def _owner_root(session_id: str, user_id: str | None) -> Path:
    owner = sha256(user_id.encode()).hexdigest() if user_id else "local"
    return artifact_root(session_id) / owner


def publish(session_id: str, path: str, *, user_id=None, cancel=None) -> dict:
    if re.fullmatch(r"[A-Za-z0-9_-]+", session_id) is None:
        raise ValueError("Invalid session ID")
    source_path = Path(path)
    if not source_path.parts or source_path.is_absolute() or ".." in source_path.parts:
        raise ValueError("Provide a file path relative to the session workspace")
    if any(ord(char) < 32 or ord(char) == 127 for char in source_path.name):
        raise ValueError("Artifact filename must not contain control characters")

    root = _owner_root(session_id, user_id)
    artifact_id = uuid.uuid4().hex
    with _open_source(workspace_path(session_id), source_path) as source:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=root) as staging:
            snapshot = Path(staging) / artifact_id
            snapshot.mkdir()
            target = snapshot / source_path.name
            with target.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    if cancel is not None and cancel.is_set():
                        raise ValueError("Publication cancelled")
                    output.write(chunk)
                size = output.tell()
            if cancel is not None and cancel.is_set():
                raise ValueError("Publication cancelled")
            snapshot.rename(root / artifact_id)

    result = _metadata(session_id, artifact_id, source_path.name, size)
    result["local_path"] = str(
        Path("data/artifacts") / session_id / root.name / artifact_id / source_path.name
    )
    return result


def _download_url(session_id: str, artifact_id: str, name: str) -> str:
    """Browser URL for a snapshot. No user id and no API key."""
    path = (
        f"/artifacts/{quote(session_id, safe='')}"
        f"/{artifact_id}/{quote(name, safe='')}"
    )
    base = (Settings().artifact_base_url or "").strip().rstrip("/")
    return f"{base}{path}" if base else path


def _metadata(session_id: str, artifact_id: str, name: str, size: int) -> dict:
    return {
        "id": artifact_id,
        "name": name,
        "bytes": size,
        "download_url": _download_url(session_id, artifact_id, name),
    }


def find(session_id: str, artifact_id: str, user_id: str | None) -> Path | None:
    if re.fullmatch(r"[a-f0-9]{32}", artifact_id) is None:
        return None
    return next((_owner_root(session_id, user_id) / artifact_id).glob("*"), None)


def _plain_filename(name: str) -> bool:
    if not name or name in {".", ".."}:
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    return not any(ord(char) < 32 or ord(char) == 127 for char in name)


def find_public(session_id: str, artifact_id: str, filename: str) -> Path | None:
    """Find a snapshot by id without knowing which user published it."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", session_id) is None:
        return None
    if re.fullmatch(r"[a-f0-9]{32}", artifact_id) is None:
        return None
    if not _plain_filename(filename):
        return None
    root = artifact_root(session_id)
    try:
        owners = sorted(
            path for path in root.iterdir()
            if not path.name.startswith(".")
            and not path.is_symlink()
            and path.is_dir()
        )
    except FileNotFoundError:
        return None
    for owner in owners:
        directory = owner / artifact_id
        try:
            if directory.is_symlink() or not directory.is_dir():
                continue
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.name != filename:
                continue
            try:
                info = entry.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                return entry
    return None


def listing(session_id: str, user_id: str | None) -> list[dict]:
    artifacts = []
    for directory in sorted(_owner_root(session_id, user_id).glob("[!.]*")):
        path = find(session_id, directory.name, user_id)
        if path is not None:
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            artifacts.append(_metadata(session_id, directory.name, path.name, size))
    return artifacts
