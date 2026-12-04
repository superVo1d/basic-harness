import fnmatch
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from pypdf import PdfReader

from agent.config import Settings
from agent.registry import tool
from agent.workspace import workspace_path

MAX_MATCH_LINE = 300
_MAX_READ_LINES = 2000
_MAX_READ_CHARS = 100_000
_MAX_LINE = 2000
_MAX_IMAGE = 15 * 1024 * 1024
_IMAGE_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


READ_FILE_SCHEMA = {
    "type": "function",
    "name": "read_file",
    "description": (
        "Read a text or PDF file from the session workspace. "
        "Each line is 'LINE|CONTENT', numbered from 1. "
        "offset is the first line. limit is how many lines (max 2000). "
        "A long page stops near 100000 characters and returns next_offset. "
        "A single line longer than 2000 characters is cut and marked truncated; "
        "the rest of that line is not returned. "
        "Call again with that offset to continue. "
        "When next_offset is absent, the read reached the end of the file."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace."},
            "offset": {
                "type": "integer",
                "default": 1,
                "description": "First line to return, 1-indexed. Use next_offset from the previous read.",
            },
            "limit": {
                "type": "integer",
                "default": 2000,
                "description": "Maximum lines to return. Capped at 2000.",
            },
        },
        "required": ["path"],
    },
}


def _resolve(session_id: str, rel: str) -> Path | None:
    """Resolve a workspace path, refusing anything outside that workspace.

    Relative paths are the normal case. An absolute path is accepted when it
    already points inside the workspace.
    """
    if not rel:
        return None
    root = workspace_path(session_id).resolve()
    raw = Path(rel)
    if raw.is_absolute():
        target = raw.resolve()
    else:
        if ".." in raw.parts:
            return None
        target = (root / rel).resolve()
    if target != root and root not in target.parents:
        return None
    return target


# Hosts that only resolve inside a container or on the loopback interface.
# When Settings.mcp_host_gateway is set, rewrite them to that host.
_CONTAINER_HOSTS = frozenset({"host.docker.internal", "localhost", "127.0.0.1", "::1"})


def host_visible_url(url: str) -> str:
    """Rewrite a container-only host to the configured gateway.

    Scheme, port, path, and query stay. An empty gateway leaves the URL as it is.
    """
    gateway = (Settings().mcp_host_gateway or "").strip()
    if not gateway:
        return url
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in _CONTAINER_HOSTS:
        return url
    netloc = parts.netloc
    at = netloc.rfind("@")
    userinfo = netloc[: at + 1] if at != -1 else ""
    port = f":{parts.port}" if parts.port is not None else ""
    return urllib.parse.urlunsplit((
        parts.scheme,
        f"{userinfo}{gateway}{port}",
        parts.path,
        parts.query,
        parts.fragment,
    ))


def _http_fallback(url: str) -> str | None:
    """Same URL over http, or None when it is not https."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https":
        return None
    return urllib.parse.urlunsplit(
        ("http", parts.netloc, parts.path, parts.query, parts.fragment)
    )


def _connection_refused(exc: BaseException) -> bool:
    """True for connection refused, including errno 111 and library wrappers."""
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ConnectionRefusedError):
            return True
        if isinstance(current, OSError) and current.errno == 111:
            return True
        for nested in (
            getattr(current, "os_error", None),
            getattr(current, "reason", None),
            current.__cause__,
        ):
            if isinstance(nested, BaseException):
                pending.append(nested)
    return False


def _page_size(offset: int, limit: int) -> tuple[int, int]:
    try:
        start = int(offset)
    except (TypeError, ValueError):
        start = 1
    try:
        count = int(limit)
    except (TypeError, ValueError):
        count = _MAX_READ_LINES
    return max(1, start), min(max(1, count), _MAX_READ_LINES)


def _fit_chars(numbered: str, max_chars: int) -> tuple[str, int]:
    """Keep whole numbered lines that fit. A single oversized line is cut."""
    if len(numbered) <= max_chars:
        kept = numbered.count("\n") + 1 if numbered else 0
        return numbered, kept
    lines = numbered.split("\n")
    chosen: list[str] = []
    used = 0
    for line in lines:
        extra = len(line) + (1 if chosen else 0)
        if used + extra > max_chars:
            break
        chosen.append(line)
        used += extra
    if not chosen:
        return lines[0][:max_chars], 1
    return "\n".join(chosen), len(chosen)


@tool(name="read_file", schema=READ_FILE_SCHEMA)
def read_file(ctx: dict, path: str, offset: int = 1, limit: int = 2000) -> str:
    """Read a file from the session workspace, one page of lines at a time."""
    target = _resolve((ctx or {}).get("session_id", ""), path)
    if target is None:
        return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    try:
        with target.open("rb") as handle:
            signature = handle.read(5)
        if signature == b"%PDF-":
            reader = PdfReader(str(target))
            lines = []
            for number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                lines.append(f"[PDF page {number}]")
                lines.extend(text.splitlines() if text else [
                    "[No extractable text; this page may be scanned. Use vision/OCR.]"
                ])
        else:
            lines = target.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return json.dumps({"error": f"file not found: {path}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)

    offset, limit = _page_size(offset, limit)
    total = len(lines)
    if offset > total:
        return json.dumps({
            "content": "",
            "total_lines": total,
            "offset": offset,
            "returned": 0,
            "hint": f"offset {offset} is past the end ({total} lines).",
        }, ensure_ascii=False)
    page = lines[offset - 1:offset - 1 + limit]
    clipped = False
    shown = []
    for index, line in enumerate(page):
        if len(line) > _MAX_LINE:
            line = f"{line[:_MAX_LINE]} …[line truncated]"
            clipped = True
        shown.append(f"{offset + index}|{line}")
    numbered = "\n".join(shown)
    content, kept = _fit_chars(numbered, _MAX_READ_CHARS)
    end = offset + kept - 1
    payload = {
        "content": content,
        "total_lines": total,
        "offset": offset,
        "returned": kept,
    }
    if end < total:
        payload["next_offset"] = end + 1
        payload["hint"] = (
            f"Showing lines {offset}-{end} of {total}. "
            f"Use offset={end + 1} to continue."
        )
        if len(content) >= _MAX_READ_CHARS or kept < len(page):
            payload["truncated"] = True
    if clipped:
        payload["truncated"] = True
        payload.setdefault(
            "hint",
            "A line was truncated. The rest of that line is not returned.",
        )
    return json.dumps(payload, ensure_ascii=False)


WRITE_FILE_SCHEMA = {
    "type": "function",
    "name": "write_file",
    "description": (
        "Write content to a file in the session workspace (creates parent dirs, "
        "overwrites). Use for scripts, reports and any artifact."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace."},
            "content": {"type": "string", "description": "Full file content."},
        },
        "required": ["path", "content"],
    },
}


PATCH_SCHEMA = {
    "type": "function",
    "name": "patch",
    "description": (
        "Replace an exact substring in a workspace file. Fails if old_string is not "
        "found, or occurs more than once unless replace_all is true."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "default": False,
                            "description": "Replace every occurrence instead of requiring uniqueness."},
        },
        "required": ["path", "old_string", "new_string"],
    },
}


SEARCH_FILES_SCHEMA = {
    "type": "function",
    "name": "search_files",
    "description": (
        "Search the session workspace. target='content' matches a regex inside files "
        "(returns file/line/text); target='files' matches paths by glob or substring."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex (content) or glob/substring (files)."},
            "target": {"type": "string", "enum": ["content", "files"], "default": "content"},
            "path": {"type": "string", "default": ".", "description": "Directory to search, relative to the workspace."},
            "limit": {"type": "integer", "default": 50, "description": "Maximum matches."},
        },
        "required": ["pattern"],
    },
}


@tool(name="write_file", schema=WRITE_FILE_SCHEMA)
def write_file(ctx: dict, path: str, content: str) -> str:
    """Write a file into the session workspace."""
    target = _resolve((ctx or {}).get("session_id", ""), path)
    if target is None:
        return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    return json.dumps({"path": path, "bytes": len(content.encode("utf-8"))}, ensure_ascii=False)


DOWNLOAD_FILE_SCHEMA = {
    "type": "function",
    "name": "download_file",
    "description": (
        "Download an image from an http or https URL into the session workspace. "
        "path is relative to the workspace and ends in .png, .jpg, .jpeg, .webp, or .gif. "
        "If the bytes are a different image type, the file is saved with the matching extension. "
        "Returns the saved path. Use vision_analyze on that path to look at the image. "
        "The saved file is a workspace draft, not a delivered result. "
        "host.docker.internal and loopback hosts are rewritten to the configured gateway."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http or https URL of the image."},
            "path": {"type": "string", "description": "Workspace path, for example images/ref.png."},
        },
        "required": ["url", "path"],
    },
}


def image_mime(data: bytes) -> str | None:
    """Media type from magic bytes, or None when the payload is not a supported image."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return None


@tool(name="download_file", schema=DOWNLOAD_FILE_SCHEMA)
def download_file(ctx: dict, url: str, path: str) -> str:
    """Save an image from a URL into the session workspace."""
    url = host_visible_url(url)
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        return json.dumps({"error": "url must be http or https"}, ensure_ascii=False)
    suffix = Path(path).suffix.lower()
    if suffix not in _IMAGE_EXT:
        return json.dumps({"error": "path must end in .png, .jpg, .jpeg, .webp, or .gif"}, ensure_ascii=False)
    target = _resolve((ctx or {}).get("session_id", ""), path)
    if target is None:
        return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    try:
        data = _fetch_bytes(url)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    mime = image_mime(data)
    if mime is None:
        return json.dumps({"error": "response is not a png, jpeg, webp, or gif"}, ensure_ascii=False)
    if mime != _IMAGE_EXT[suffix]:
        path = str(Path(path).with_suffix(_MIME_EXT[mime]))
        target = _resolve((ctx or {}).get("session_id", ""), path)
        if target is None:
            return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    return json.dumps({"path": path, "bytes": len(data), "media_type": mime}, ensure_ascii=False)


def _read_http(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "agent"})
    opener = urllib.request.build_opener(_HttpOnlyRedirect())
    with opener.open(request, timeout=30) as response:
        chunks = []
        total = 0
        while True:
            block = response.read(64 * 1024)
            if not block:
                break
            total += len(block)
            if total > _MAX_IMAGE:
                raise ValueError("image is larger than 15MB")
            chunks.append(block)
    return b"".join(chunks)


def _fetch_bytes(url: str) -> bytes:
    """GET url. One https connection-refused failure is retried over http."""
    fallback = _http_fallback(url)
    try:
        return _read_http(url)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        if fallback is None or not _connection_refused(exc):
            raise ValueError(str(exc.reason)) from exc
    try:
        return _read_http(fallback)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ValueError(str(exc.reason)) from exc


class _HttpOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme not in ("http", "https"):
            raise urllib.error.HTTPError(
                req.full_url, code, "redirect left http", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@tool(name="patch", schema=PATCH_SCHEMA)
def patch(ctx: dict, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """Replace an exact substring in a workspace file."""
    target = _resolve((ctx or {}).get("session_id", ""), path)
    if target is None:
        return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return json.dumps({"error": f"file not found: {path}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)

    count = text.count(old_string)
    if count == 0:
        return json.dumps({"error": "old_string not found"}, ensure_ascii=False)
    if count > 1 and not replace_all:
        return json.dumps({"error": f"old_string occurs {count} times; add context or set replace_all"}, ensure_ascii=False)
    target.write_text(text.replace(old_string, new_string, -
                      1 if replace_all else 1), encoding="utf-8")
    return json.dumps({"path": path, "replaced": count if replace_all else 1}, ensure_ascii=False)


@tool(name="search_files", schema=SEARCH_FILES_SCHEMA)
def search_files(ctx: dict, pattern: str, target: str = "content", path: str = ".", limit: int = 50) -> str:
    """Search files in the session workspace by content or path."""
    session_id = (ctx or {}).get("session_id", "")
    base = _resolve(session_id, path or ".")
    if base is None or not base.exists():
        return json.dumps({"error": f"invalid search path: {path}"}, ensure_ascii=False)
    root = workspace_path(session_id)
    limit = max(1, int(limit))
    matches: list = []

    if target == "files":
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(p.name, pattern) or pattern in rel:
                matches.append(rel)
            if len(matches) >= limit:
                break
        return json.dumps({"matches": matches}, ensure_ascii=False)

    try:
        rx = re.compile(pattern)
    except re.error as e:
        return json.dumps({"error": f"bad regex: {e}"}, ensure_ascii=False)

    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                matches.append({"path": p.relative_to(root).as_posix(),
                               "line": i, "text": line[:MAX_MATCH_LINE]})
                if len(matches) >= limit:
                    break
        if len(matches) >= limit:
            break
    return json.dumps({"matches": matches}, ensure_ascii=False)
