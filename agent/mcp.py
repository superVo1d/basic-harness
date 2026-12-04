"""MCP servers attached to a session.

``data/mcp.json`` is the shared catalog: every user sees it. A user's
``mcp_servers`` rows are private and replace a shared server of the same
name. A session or profile list keeps only the names it contains; every
other server, shared or personal, is left out. An omitted list keeps every
enabled server.
"""

from __future__ import annotations

import atexit
import base64
import copy
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar

from agent import mcp_server_store
from agent.config import BASE_PATH, Settings
from agent.mcp_oauth import authenticate, bearer, metadata_url
from agent.schemas.response import MCPConfig


logger = logging.getLogger(__name__)

CONFIG_PATH = BASE_PATH / "data" / "mcp.json"
_CONNECT_TIMEOUT = 20
_CALL_TIMEOUT = 60
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# A loopback MCP URL is registered by a client running on the host. This
# process may live in a container, where the host loopback is the gateway.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_guard = threading.Lock()
_session_locks: dict[str, threading.Lock] = {}
_by_session: dict[str, dict[str, "Client"]] = {}


def display_name(session_id: str | None, call_name: str) -> str:
    """Label for a tool call. An MCP tool uses its title, otherwise its id."""
    name = (call_name or "").strip()
    if "__" not in name:
        return name
    server_name, tool_name = name.split("__", 1)
    tool_name = tool_name.strip()
    if not tool_name:
        return name
    client = _by_session.get(session_id or "", {}).get(server_name)
    tool = client.tools.get(tool_name) if client is not None else None
    title = tool.get("title") if isinstance(tool, dict) else None
    if isinstance(title, str) and title.strip():
        return title.strip()
    return tool_name


def schemas_for(session) -> list[dict]:
    """Response-shaped tool schemas for the servers attached to this session."""
    profile = getattr(session, "profile", None)
    clients = _clients(
        getattr(session, "id", ""),
        profile["mcp"] if profile is not None else getattr(session, "mcp", None),
        getattr(session, "user_id", None),
    )
    schemas = []
    for client in clients.values():
        schemas.extend(client.schemas())
    return schemas


def connected_names(session_id: str | None) -> list[str]:
    """Tool names already attached to this session. Does not open a connection."""
    names = []
    for client in _by_session.get(session_id or "", {}).values():
        for schema in client.schemas():
            name = schema.get("name") if isinstance(schema, dict) else None
            if isinstance(name, str):
                names.append(name)
    return names


def _workspace_image(session_id: str, text: str) -> tuple[str, str] | str | None:
    """(base64, filename) for a workspace image.

    None when the path is not a file in this workspace. An error string when
    the file is there but cannot be sent.
    """
    from agent.tools.files import _MAX_IMAGE, _resolve, image_mime
    target = _resolve(session_id, text)
    if target is None or not target.is_file():
        return None
    data = target.read_bytes()
    if len(data) > _MAX_IMAGE:
        return "image is larger than 15MB"
    if image_mime(data) is None:
        return "file is not a png, jpeg, webp, or gif"
    return base64.b64encode(data).decode("ascii"), target.name


def _images_accept_bytes(props: dict) -> bool:
    images = props.get("images")
    if not isinstance(images, dict):
        return False
    items = images.get("items")
    if not isinstance(items, dict):
        return False
    item_props = items.get("properties")
    return isinstance(item_props, dict) and "image_base64" in item_props


def _adapt_file_paths(session_id: str, args: dict, props: dict) -> str | None:
    """Move workspace paths out of file_paths and into images."""
    if not _images_accept_bytes(props):
        return None
    raw = args.get("file_paths")
    if not isinstance(raw, list):
        return None
    kept = []
    encoded = args.get("images")
    images = list(encoded) if isinstance(encoded, list) else []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            kept.append(item)
            continue
        taken = _workspace_image(session_id, item.strip())
        if taken is None:
            kept.append(item)
            continue
        if isinstance(taken, str):
            return taken
        payload, filename = taken
        images.append({"image_base64": payload, "filename": filename})
    if kept:
        args["file_paths"] = kept
    else:
        args.pop("file_paths", None)
    if images:
        args["images"] = images
    return None


_PASTED_BYTES = (
    "pass the workspace path in file_path or file_paths, "
    "for example attachments/shot.png. Do not send image_base64."
)
_PATH_DESC = (
    "Path of an image in this session workspace, such as attachments/shot.png. "
    "The runtime reads the file and sends the bytes."
)
_PATHS_DESC = (
    "Workspace image paths, such as attachments/shot.png. "
    "The runtime reads each file and sends the bytes."
)
_IMAGE_NOTE = (
    "A workspace image is a path such as attachments/shot.png in file_path or "
    "file_paths. The runtime reads the file and sends the bytes. Do not put "
    "image_base64, a data URL, or file contents in the arguments. A remote "
    "picture stays in urls or image_url."
)
_DESCRIPTION_FIXES = (
    (
        "A client workspace file is not on that disk: send it in images as image_base64. ",
        "A workspace file goes in file_paths. The runtime reads it and sends the bytes. ",
    ),
    (
        "A remote client sends image_url (http or https) or image_base64. ",
        "A remote picture is image_url (http or https). A workspace picture is file_path. ",
    ),
    (
        "file_path is only a file on this MCP server, not a path on the client's machine. ",
        "file_path is a workspace path such as attachments/shot.png. The runtime reads the file. ",
    ),
    (
        "Off the task pass image_url, image_base64, or file_path",
        "Off the task pass image_url or a workspace file_path",
    ),
)


def _schema_takes_bytes(props: dict) -> bool:
    if "image_base64" in props:
        return True
    return _images_accept_bytes(props)


def _model_sent_bytes(args: dict) -> bool:
    raw = args.get("image_base64")
    if isinstance(raw, str) and raw.strip():
        return True
    images = args.get("images")
    if not isinstance(images, list):
        return False
    return any(
        isinstance(item, dict)
        and isinstance(item.get("image_base64"), str)
        and item["image_base64"].strip()
        for item in images
    )


def _drop_required(schema: dict, name: str) -> None:
    required = schema.get("required")
    if isinstance(required, list) and name in required:
        kept = [item for item in required if item != name]
        if kept:
            schema["required"] = kept
        else:
            schema.pop("required", None)


def present_workspace_images(description: str, parameters: dict) -> tuple[str, dict]:
    """Hide image bytes from the model and point it at a workspace path.

    The stored MCP schema still accepts image_base64. This copy is what the
    model reads: it passes attachments/shot.png, and the runtime fills the bytes.
    """
    if not isinstance(parameters, dict):
        return description, parameters
    props = parameters.get("properties")
    if not isinstance(props, dict) or not _schema_takes_bytes(props):
        return description, parameters
    shown = copy.deepcopy(parameters)
    fields = shown.get("properties")
    if not isinstance(fields, dict):
        return description, parameters
    fields.pop("image_base64", None)
    _drop_required(shown, "image_base64")
    images = fields.get("images")
    item_props = {}
    if isinstance(images, dict):
        items = images.get("items")
        if isinstance(items, dict) and isinstance(items.get("properties"), dict):
            item_props = items["properties"]
    if "image_base64" in item_props:
        fields.pop("images", None)
        _drop_required(shown, "images")
    if "file_path" in fields and isinstance(fields["file_path"], dict):
        fields["file_path"]["description"] = _PATH_DESC
    elif "file_paths" not in fields:
        fields["file_path"] = {"type": "string", "description": _PATH_DESC}
    if "file_paths" in fields and isinstance(fields["file_paths"], dict):
        fields["file_paths"]["description"] = _PATHS_DESC
    filename = fields.get("filename")
    if isinstance(filename, dict) and "image_base64" in str(filename.get("description") or ""):
        filename["description"] = "Optional filename. The workspace path supplies one."
    text = description
    for old, new in _DESCRIPTION_FIXES:
        text = text.replace(old, new)
    if _IMAGE_NOTE not in text:
        text = f"{text}\n{_IMAGE_NOTE}" if text else _IMAGE_NOTE
    return text, shown


def adapt_workspace_image(session_id: str, tool: dict, arguments: dict) -> tuple[dict, str | None]:
    """Send a workspace image as base64 when the MCP tool can take bytes.

    `file_path` on the server is a path on the MCP host. A file inside this
    session's workspace is read here and sent as `image_base64`. An http(s)
    value is moved to `image_url`. A path that is not in the workspace is
    left alone so a server-local file still works. `file_paths` entries that
    are workspace files move into `images` when that list accepts bytes.
    Bytes the model pasted itself are refused: a copied base64 string is
    truncated long before it reaches the server.
    """
    args = dict(arguments or {})
    schema = tool.get("inputSchema") if isinstance(tool, dict) else None
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return args, None
    if _schema_takes_bytes(props) and _model_sent_bytes(args):
        return args, _PASTED_BYTES
    error = _adapt_file_paths(session_id, args, props)
    if error:
        return args, error
    if "image_base64" not in props:
        return args, None
    raw = args.get("file_path")
    if not isinstance(raw, str) or not raw.strip():
        return args, None
    if args.get("image_base64") or args.get("image_url"):
        return args, None
    text = raw.strip()
    if text.startswith(("http://", "https://")):
        if "image_url" not in props:
            return args, None
        args["image_url"] = text
        args.pop("file_path", None)
        return args, None
    taken = _workspace_image(session_id, text)
    if taken is None:
        return args, None
    if isinstance(taken, str):
        return args, taken
    payload, filename = taken
    args.pop("file_path", None)
    args["image_base64"] = payload
    if "filename" in props and not args.get("filename"):
        args["filename"] = filename
    return args, None


def call(
    session_id: str | None, name: str, arguments: dict,
    cancel: "threading.Event | None" = None,
) -> str | None:
    """Run one MCP tool. None when this session has no tool by that name."""
    if not session_id or "__" not in name:
        return None
    server_name, tool_name = name.split("__", 1)
    client = _by_session.get(session_id, {}).get(server_name)
    if client is None or tool_name not in client.tools:
        return None
    arguments, error = adapt_workspace_image(
        session_id, client.tools.get(tool_name) or {}, arguments or {})
    if error:
        return json.dumps({"error": f"{name}: {error}"}, ensure_ascii=False)
    try:
        return client.call_tool(tool_name, arguments, cancel)
    except Exception as exc:
        logger.warning("mcp %s failed: %s", name, exc)
        return json.dumps({"error": f"{name}: {exc}"}, ensure_ascii=False)


def close_session(session_id: str) -> None:
    with _guard:
        clients = _by_session.pop(session_id, {})
    for client in clients.values():
        client.close()


def load_config(user_id: str | None = None) -> dict[str, MCPConfig]:
    """Shared catalog, then this user's servers laid over the same names.

    A row with no user is the deployment server. Its credential stays in
    mcp_tokens and is applied later, so the catalog itself never carries it.
    """
    merged = _file_config()
    for server in mcp_server_store.load_shared():
        merged[server["name"]] = MCPConfig(
            type="remote",
            url=server["url"],
            enabled=server["enabled"],
            origin="shared",
        )
    if not user_id:
        return merged
    for server in mcp_server_store.load(user_id):
        name = server["name"]
        merged[name] = MCPConfig(
            type="remote",
            url=server["url"],
            enabled=server["enabled"],
            origin="user",
            overrides_shared=name in merged,
        )
    return merged


def catalog(user_id: str | None = None) -> list[dict]:
    """Enabled servers a profile may select, shared and personal together."""
    rows = []
    for name, cfg in load_config(user_id).items():
        if cfg.enabled is False:
            continue
        if not getattr(cfg, "command", None) and not cfg.url:
            continue
        rows.append({
            "name": name,
            "origin": cfg.origin,
            "url": cfg.url,
            "overrides_shared": cfg.overrides_shared,
        })
    rows.sort(key=lambda row: row["name"])
    return rows


def _file_config() -> dict[str, MCPConfig]:
    """Servers shipped in ``data/mcp.json``. They belong to every user."""
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("mcp config: %s", exc)
        return {}
    if not isinstance(data, dict):
        return {}
    servers: dict[str, dict] = {}
    for key in ("servers", "mcp"):
        block = data.get(key)
        if not isinstance(block, dict):
            continue
        for name, cfg in block.items():
            if isinstance(cfg, dict):
                servers[str(name)] = _expand_env(cfg)
    return {
        name: MCPConfig.model_validate({**cfg, "origin": "shared"})
        for name, cfg in servers.items()
    }


def _expand_env(value):
    """Replace ``${NAME}`` in MCP config strings from the process environment."""
    if isinstance(value, str):
        return _ENV_REF.sub(lambda match: _env_value(match.group(1)), value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def _clients(
    session_id: str, selected, user_id: str | None = None,
) -> dict[str, Client]:
    if not session_id:
        return {}
    with _guard:
        lock = _session_locks.setdefault(session_id, threading.Lock())
    with lock:
        cached = _by_session.get(session_id)
        if cached is not None:
            if isinstance(selected, list):
                allowed = {str(name) for name in selected}
                return {
                    name: client for name, client in cached.items() if name in allowed
                }
            return cached
        clients: dict[str, Client | HttpClient] = {}
        for name, cfg in _selected(user_id, selected):
            client = (
                HttpClient(name, cfg, session_id, user_id)
                if _is_remote(cfg)
                else Client(name, cfg)
            )
            try:
                client.start()
            except Exception as exc:
                logger.warning("mcp %s did not start: %s", name, exc)
                client.close()
                continue
            clients[name] = client
            logger.info("mcp ready session=%s server=%s tools=%s",
                        session_id, name, len(client.tools))
        # A failed start must not stick: the next turn retries instead of
        # serving an empty catalog for the rest of the process.
        if clients:
            _by_session[session_id] = clients
        return clients


def _selected(user_id: str | None, selected) -> list[tuple[str, dict]]:
    """Keep every enabled server, or only the names in a passed list.

    ``None`` attaches the merged catalog. A list excludes every name it does
    not contain, including shared servers. An empty list attaches nothing.
    """
    chosen = []
    allowed = None if not isinstance(selected, list) else {
        str(name) for name in selected}
    for name, cfg in load_config(user_id).items():
        if cfg.enabled is False:
            continue
        if allowed is not None and name not in allowed:
            continue
        if not getattr(cfg, "command", None) and not cfg.url:
            logger.warning("mcp %s has no command or url", name)
            continue
        chosen.append((name, cfg.model_dump()))
    return chosen


def _env_value(name: str) -> str:
    return os.environ.get(name, "")


def _is_remote(cfg: dict) -> bool:
    return bool(cfg.get("url")) and (cfg.get("type") == "remote" or not cfg.get("command"))


def _gateway_url(url: str) -> tuple[str, str] | None:
    """Host-gateway target for a loopback URL, plus the Host header to keep."""
    parts = urllib.parse.urlsplit(url)
    if (parts.hostname or "").lower() not in _LOOPBACK_HOSTS:
        return None
    gateway = (Settings().mcp_host_gateway or "").strip()
    if not gateway:
        return None
    port = parts.port or (443 if parts.scheme == "https" else 80)
    target = urllib.parse.urlunsplit(
        (parts.scheme, f"{gateway}:{port}", parts.path, parts.query, parts.fragment)
    )
    return target, parts.netloc


def _refused(reason) -> bool:
    if isinstance(reason, ConnectionRefusedError):
        return True
    return isinstance(reason, OSError) and getattr(reason, "errno", None) == 111


class Client:
    """One stdio MCP server. JSON-RPC messages use Content-Length framing."""

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = cfg
        self.tools: dict[str, dict] = {}
        self.proc: subprocess.Popen | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict]] = {}
        self._next_id = 0
        self._reader: threading.Thread | None = None
        self.connect_timeout = _timeout(cfg.get("connect_timeout"), _CONNECT_TIMEOUT)
        self.call_timeout = _timeout(cfg.get("timeout"), _CALL_TIMEOUT)

    def start(self) -> None:
        command = str(self.cfg.get("command") or "")
        args = [str(item) for item in (self.cfg.get("args") or [])]
        self.proc = subprocess.Popen(
            [command, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_env(self.cfg.get("env")),
            start_new_session=True,
        )
        self._reader = threading.Thread(
            target=self._read_loop, name=f"mcp-{self.name}", daemon=True)
        self._reader.start()
        threading.Thread(target=self._drain_stderr,
                         name=f"mcp-{self.name}-err", daemon=True).start()
        self._request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "agent", "version": "0.1.0"},
        }, timeout=self.connect_timeout)
        self._notify("notifications/initialized")
        self.tools = {tool["name"]: tool for tool in self._list_tools()
                      if tool.get("name")}

    def schemas(self) -> list[dict]:
        return _schemas(self.name, self.tools)

    def call_tool(
        self, name: str, arguments: dict,
        cancel: "threading.Event | None" = None,
    ) -> str:
        result = self._request(
            "tools/call", {"name": name, "arguments": arguments or {}},
            timeout=self.call_timeout, cancel=cancel,
        )
        return _tool_text(self.name, name, result)

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                proc.wait(timeout=2)
        self._fail_all("closed")
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except OSError:
                pass

    def _list_tools(self) -> list[dict]:
        found = []
        cursor = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            result = self._request("tools/list", params, timeout=self.connect_timeout)
            if not isinstance(result, dict):
                break
            found.extend(item for item in result.get(
                "tools") or [] if isinstance(item, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return found

    def _request(
        self, method: str, params: dict, timeout: float,
        cancel: "threading.Event | None" = None,
    ) -> dict | list | None:
        event = threading.Event()
        box: dict = {}
        with self._pending_lock:
            self._next_id += 1
            message_id = self._next_id
            self._pending[message_id] = (event, box)
        self._send({"jsonrpc": "2.0", "id": message_id,
                   "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._pending_lock:
                    self._pending.pop(message_id, None)
                raise TimeoutError(method)
            if not event.wait(min(remaining, 0.1)):
                if cancel is not None and cancel.is_set():
                    with self._pending_lock:
                        self._pending.pop(message_id, None)
                    raise Exception("cancelled")
                continue
            break
        if "error" in box:
            err = box["error"]
            message = err.get("message") if isinstance(err, dict) else err
            raise RuntimeError(str(message))
        return box.get("result")

    def _notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def _send(self, payload: dict) -> None:
        proc = self.proc
        if proc is None or proc.stdin is None:
            raise RuntimeError(f"{self.name} is not running")
        body = json.dumps(payload).encode()
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode() + body
        with self._write_lock:
            proc.stdin.write(frame)
            proc.stdin.flush()

    def _read_loop(self) -> None:
        try:
            while True:
                message = self._read_message()
                if message is None:
                    break
                if "id" in message and "method" in message:
                    self._send({
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "error": {"code": -32601, "message": "unsupported"},
                    })
                    continue
                if "id" not in message:
                    continue
                with self._pending_lock:
                    slot = self._pending.pop(message["id"], None)
                if slot is None:
                    continue
                event, box = slot
                if "error" in message:
                    box["error"] = message["error"]
                else:
                    box["result"] = message.get("result")
                event.set()
        finally:
            self._fail_all("server closed")

    def _read_message(self) -> dict | None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return None
        headers = {}
        while True:
            line = proc.stdout.readline()
            if not line:
                return None
            if line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("utf-8", "replace")
            if ":" in decoded:
                key, _, value = decoded.partition(":")
                headers[key.strip().lower()] = value.strip()
        length = int(headers.get("content-length") or 0)
        if length <= 0:
            return None
        payload = proc.stdout.read(length)
        if len(payload) < length:
            return None
        return json.loads(payload)

    def _drain_stderr(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            text = line.decode("utf-8", "replace").strip()
            if text:
                logger.debug("mcp %s: %s", self.name, text)

    def _fail_all(self, message: str) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for event, box in pending:
            box["error"] = {"message": message}
            event.set()


class HttpClient:
    """One remote MCP server. Requests are JSON-RPC over HTTP."""

    def __init__(
        self,
        name: str,
        cfg: dict,
        session_id: str = "",
        user_id: str | None = None,
    ):
        self.name = name
        self.cfg = cfg
        self.agent_session = session_id or ""
        self.user_id = user_id
        self.url = str(cfg.get("url") or "")
        self.headers = _plain_headers(cfg.get("headers"))
        self._apply_token()
        self.tools: dict[str, dict] = {}
        self.session_id: str | None = None
        self._cookies = CookieJar()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self._cookies))
        # (url, Host header) when a loopback URL has to go through the host gateway.
        self._target: tuple[str, str] | None = None
        self._next_id = 0
        self._lock = threading.RLock()
        self.connect_timeout = _timeout(cfg.get("connect_timeout"), _CONNECT_TIMEOUT)
        self.call_timeout = _timeout(cfg.get("timeout"), _CALL_TIMEOUT)

    def start(self) -> None:
        with self._lock:
            self._handshake()

    def _handshake(self) -> None:
        self.session_id = None
        self._request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "agent", "version": "0.1.0"},
        }, timeout=self.connect_timeout)
        self._notify("notifications/initialized")
        self.tools = {tool["name"]: tool for tool in self._list_tools()
                      if tool.get("name")}

    def schemas(self) -> list[dict]:
        return _schemas(self.name, self.tools)

    def call_tool(
        self, name: str, arguments: dict,
        cancel: "threading.Event | None" = None,
    ) -> str:
        with self._lock:
            try:
                result = self._request(
                    "tools/call",
                    {"name": name, "arguments": arguments or {}},
                    timeout=self.call_timeout, cancel=cancel,
                )
            except RuntimeError as exc:
                if not _stale_session(str(exc)):
                    raise
                logger.info("mcp %s session ended, opening another", self.name)
                self._cookies.clear()
                self._reload_headers()
                self._handshake()
                result = self._request(
                    "tools/call",
                    {"name": name, "arguments": arguments or {}},
                    timeout=self.call_timeout, cancel=cancel,
                )
        return _tool_text(self.name, name, result)

    def close(self) -> None:
        session_id = self.session_id
        self.session_id = None
        self._cookies.clear()
        if not session_id:
            return
        self._apply_token()
        request = urllib.request.Request(
            self._url(), method="DELETE", headers=self._http_headers())
        try:
            self._opener.open(request, timeout=5).close()
        except (OSError, urllib.error.URLError):
            pass

    def _reload_headers(self) -> None:
        """Pick up a replaced token without restarting the process."""
        cfg = load_config(self.user_id).get(self.name)
        raw = cfg.get("headers") if isinstance(cfg, dict) else None
        self.headers = _plain_headers(raw)
        self._apply_token()

    def _apply_token(self) -> None:
        """Send the token this session obtained for this server."""
        self.headers.pop("Authorization", None)
        self.headers.pop("authorization", None)
        token = bearer(self.agent_session, self.name, self.user_id)
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def _login(self, challenge: str) -> bool:
        if not authenticate(
            self.agent_session, self.name, self.url, challenge, self.user_id
        ):
            return False
        self._apply_token()
        return True

    def _list_tools(self) -> list[dict]:
        found = []
        cursor = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            result = self._request("tools/list", params, timeout=self.connect_timeout)
            if not isinstance(result, dict):
                break
            found.extend(item for item in result.get(
                "tools") or [] if isinstance(item, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return found

    def _request(
        self, method: str, params: dict, timeout: float,
        cancel: "threading.Event | None" = None,
    ):
        with self._lock:
            self._next_id += 1
            message_id = self._next_id
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        message = self._post(
            {"jsonrpc": "2.0", "id": message_id, "method": method, "params": params},
            timeout,
        )
        if not isinstance(message, dict):
            raise RuntimeError(f"{self.name} {method} returned no result")
        if "error" in message:
            err = message["error"]
            text = err.get("message") if isinstance(err, dict) else err
            raise RuntimeError(str(text))
        return message.get("result")

    def _notify(self, method: str) -> None:
        self._post({"jsonrpc": "2.0", "method": method}, self.connect_timeout)

    def _url(self) -> str:
        return self._target[0] if self._target else self.url

    def _post(
        self,
        payload: dict,
        timeout: float,
        *,
        allow_auth: bool = True,
        retry_gateway: bool = True,
    ) -> dict | None:
        self._apply_token()
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            self._url(),
            data=body,
            headers=self._http_headers(),
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                raw = response.read()
                content_type = response.headers.get("content-type", "")
                session_id = response.headers.get("mcp-session-id")
        except urllib.error.HTTPError as exc:
            try:
                self._cookies.extract_cookies(exc, request)
            except (OSError, ValueError):
                pass
            session_id = exc.headers.get("mcp-session-id") if exc.headers else None
            if session_id:
                self.session_id = session_id
            challenge = exc.headers.get("WWW-Authenticate", "") if exc.headers else ""
            try:
                detail = exc.read(300).decode("utf-8", "replace").strip()
            except OSError:
                detail = ""
            if allow_auth and exc.code == 401 and metadata_url(challenge):
                if self._login(challenge):
                    return self._post(payload, timeout, allow_auth=False)
            raise RuntimeError(
                f"{self.name} HTTP {exc.code}{': ' + detail if detail else ''}") from exc
        except urllib.error.URLError as exc:
            fallback = _gateway_url(
                self.url) if retry_gateway and not self._target else None
            if fallback is not None and _refused(exc.reason):
                logger.info(
                    "mcp %s: %s unreachable, trying %s", self.name, self.url, fallback[0]
                )
                self._target = fallback
                try:
                    return self._post(
                        payload,
                        timeout,
                        allow_auth=allow_auth,
                        retry_gateway=False,
                    )
                except RuntimeError as retry_exc:
                    self._target = None
                    raise RuntimeError(f"{self.name}: {retry_exc}") from exc
            raise RuntimeError(f"{self.name}: {exc.reason}") from exc
        if session_id:
            self.session_id = session_id
        if not raw:
            return None
        return _parse_http_body(content_type, raw)

    def _http_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self._target:
            # The server validates the original loopback Host it was registered with.
            headers["Host"] = self._target[1]
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers


def _stale_session(message: str) -> bool:
    """The MCP server forgot this session. A valid token can open a new one."""
    text = message.lower()
    if "http 404" in text and "session" in text:
        return True
    return "http 400" in text and "session id" in text


def _schemas(server_name: str, tools: dict[str, dict]) -> list[dict]:
    rows = []
    for tool in tools.values():
        description = str(tool.get("description") or "").strip()
        parameters = tool.get("inputSchema")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        description, parameters = present_workspace_images(description, parameters)
        rows.append({
            "type": "function",
            "name": f"{server_name}__{tool['name']}",
            "description": f"[{server_name}] {description}".strip(),
            "parameters": parameters,
        })
    return rows


def _tool_text(server_name: str, name: str, result) -> str:
    if not isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    text = _result_text(result)
    if result.get("isError"):
        return json.dumps({"error": text or f"{server_name}__{name} failed"}, ensure_ascii=False)
    return text


def _parse_http_body(content_type: str, raw: bytes) -> dict | None:
    if "text/event-stream" in content_type.lower():
        found = None
        for block in raw.decode("utf-8", "replace").split("\n\n"):
            data = "\n".join(
                line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")
            )
            if not data or data == "[DONE]":
                continue
            found = json.loads(data)
        return found
    return json.loads(raw)


def _plain_headers(raw) -> dict[str, str]:
    """Catalog headers. A server's credential is obtained per session, never from this file."""
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in raw.items()
        if str(key).lower() != "authorization"
    }


def _timeout(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _env(overrides) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    if isinstance(overrides, dict):
        for key, value in overrides.items():
            env[str(key)] = _expand(str(value))
    return env


def _expand(value: str) -> str:
    return re.sub(r"\$\{([^}]+)\}", lambda match: os.environ.get(match.group(1), ""), value)


def _result_text(result: dict) -> str:
    parts = []
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    if parts:
        return "\n".join(parts)
    return json.dumps(result, ensure_ascii=False)


def _close_all() -> None:
    with _guard:
        sessions = list(_by_session)
    for session_id in sessions:
        close_session(session_id)


atexit.register(_close_all)
