"""OAuth for a remote MCP server.

The agent does not know which product sits behind the server. A 401 carries
``resource_metadata``; this module registers, builds an authorization URL, and
asks whoever is driving the session for the code. The driver returns that code
on the session. The token is stored for this session and this server, then sent
as ``Authorization``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from agent.config import BASE_PATH
from agent import mcp_server_store, mcp_token_store


logger = logging.getLogger(__name__)

ROOT = BASE_PATH / "data" / "mcp-tokens"
REDIRECT_URI = "http://127.0.0.1/oauth/callback"
_WAIT_SECONDS = 25
_SKEW_SECONDS = 30
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_METADATA = re.compile(r'resource_metadata=(?:"([^"]+)"|([^\s,]+))', re.IGNORECASE)
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}

_guard = threading.Lock()
_locks: dict[tuple[str, str], threading.RLock] = {}
_askers: dict[str, object] = {}
_pending: dict[tuple[str, str], tuple[threading.Event, dict]] = {}


def bind(session_id: str, asker) -> None:
    """Asker blocks until the session's client returns an authorization code."""
    if asker is None:
        _askers.pop(session_id, None)
        return
    _askers[session_id] = asker


def wait(session_id: str, state: str, cancel=None, timeout: float = _WAIT_SECONDS) -> str | None:
    """Block until ``deliver`` gets a code for this state."""
    event = threading.Event()
    box: dict = {}
    key = (session_id, state)
    with _guard:
        _pending[key] = (event, box)
    try:
        deadline = time.monotonic() + timeout
        while not event.wait(0.25):
            if cancel is not None and cancel.is_set():
                return None
            if time.monotonic() >= deadline:
                return None
        if box.get("error"):
            return None
        code = box.get("code")
        return code.strip() if isinstance(code, str) and code.strip() else None
    finally:
        with _guard:
            current = _pending.get(key)
            if current is not None and current[0] is event:
                _pending.pop(key, None)


def deliver(session_id: str, state: str, code: str = "", error: str = "") -> bool:
    """Hand a code, or a failure, to the handshake waiting on this state."""
    with _guard:
        slot = _pending.get((session_id, state))
    if slot is None:
        return False
    slot[1]["code"] = code
    slot[1]["error"] = error
    slot[0].set()
    return True


def bearer(session_id: str, server: str, user_id: str | None = None) -> str:
    """Access token for this session or user and server. Empty when it has to be issued again."""
    if not _safe(session_id) or not _safe(server):
        return ""
    with _lock(user_id or session_id, server):
        record = _load(session_id, server, user_id)
        access = record.get("access_token") or ""
        if not access:
            return ""
        if _current(record):
            return access
        fresh = _refresh(session_id, server, record, user_id)
        if fresh and fresh.get("access_token"):
            return fresh["access_token"]
        return ""


def authenticate(
    session_id: str,
    server: str,
    mcp_url: str,
    challenge: str,
    user_id: str | None = None,
) -> bool:
    """Run the authorization-code flow. False leaves the MCP server disconnected."""
    try:
        return _authenticate(session_id, server, mcp_url, challenge, user_id)
    except Exception as exc:
        logger.warning("mcp oauth %s failed: %s", server, exc)
        return False


def metadata_url(header: str) -> str:
    match = _METADATA.search(header or "")
    if match is None:
        return ""
    return match.group(1) or match.group(2) or ""


def endpoint_for(mcp_url: str, advertised: str) -> str:
    """Use the MCP origin when this process talks to a loopback server.

    A local server often advertises its public name. The routes are on the
    same process the client already reached.
    """
    mcp = urllib.parse.urlsplit(mcp_url)
    host = (mcp.hostname or "").lower()
    if host not in _LOOPBACK or not mcp.scheme or not mcp.netloc:
        return advertised
    advertised_parts = urllib.parse.urlsplit(advertised)
    return urllib.parse.urlunsplit((
        mcp.scheme,
        mcp.netloc,
        advertised_parts.path,
        advertised_parts.query,
        "",
    ))


def _authenticate(
    session_id: str,
    server: str,
    mcp_url: str,
    challenge: str,
    user_id: str | None = None,
) -> bool:
    if not _safe(session_id) or not _safe(server):
        return False
    if _askers.get(session_id) is None:
        logger.warning("mcp oauth %s has no client to approve it", server)
        return False
    raw = metadata_url(challenge)
    if not raw:
        return False
    protected_url = endpoint_for(mcp_url, raw)
    protected = _get_json(protected_url)
    servers = protected.get("authorization_servers") if isinstance(
        protected, dict) else None
    if not isinstance(servers, list) or not servers or not isinstance(servers[0], str):
        return False
    issuer = endpoint_for(mcp_url, servers[0].rstrip("/"))
    metadata = _get_json(issuer + "/.well-known/oauth-authorization-server")
    if not isinstance(metadata, dict):
        return False
    token_endpoint = _endpoint(mcp_url, metadata.get("token_endpoint"))
    registration = _endpoint(mcp_url, metadata.get("registration_endpoint"))
    authorization = _endpoint(mcp_url, metadata.get("authorization_endpoint"))
    if not token_endpoint or not registration or not authorization:
        return False
    client_id = _register(registration)
    if not client_id:
        return False
    verifier = secrets.token_urlsafe(48)
    code_challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("ascii")).digest()
    ).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(18)
    resource = protected.get("resource") if isinstance(
        protected.get("resource"), str) else mcp_url
    query = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": REDIRECT_URI,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
        "resource": resource,
    }
    authorization_url = authorization + "?" + urllib.parse.urlencode(query)
    asker = _askers.get(session_id)
    if asker is None:
        return False
    code = asker(server, authorization_url, state)
    if not isinstance(code, str) or not code.strip():
        return False
    issued = _exchange(token_endpoint, {
        "grant_type": "authorization_code",
        "code": code.strip(),
        "redirect_uri": REDIRECT_URI,
        "client_id": client_id,
        "code_verifier": verifier,
        "resource": resource,
    })
    if issued is None:
        return False
    _store(session_id, server, issued, token_endpoint, client_id, resource, user_id)
    return True


def _register(url: str) -> str:
    body = _post_json(url, {
        "redirect_uris": [REDIRECT_URI],
        "grant_types": ["authorization_code"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "client_name": "agent",
    })
    client_id = body.get("client_id") if isinstance(body, dict) else None
    return client_id.strip() if isinstance(client_id, str) and client_id.strip() else ""


def _exchange(url: str, fields: dict) -> dict | None:
    payload = urllib.parse.urlencode(fields).encode()
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with _open(request, 20) as response:
            body = json.loads(response.read().decode())
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError) as exc:
        logger.warning("mcp oauth token exchange failed: %s", exc)
        return None
    if not isinstance(body, dict):
        return None
    access = body.get("access_token")
    if not isinstance(access, str) or not access.strip():
        return None
    refresh = body.get("refresh_token")
    return {
        "access_token": access.strip(),
        "refresh_token": refresh.strip() if isinstance(refresh, str) and refresh.strip() else "",
        "expires_at": _response_expiry(body),
    }


def _refresh(
    session_id: str,
    server: str,
    record: dict,
    user_id: str | None = None,
) -> dict | None:
    refresh = record.get("refresh_token") or ""
    endpoint = record.get("token_endpoint") or ""
    client_id = record.get("client_id") or ""
    if not refresh or not endpoint or not client_id:
        return None
    issued = _exchange(endpoint, {
        "grant_type": "refresh_token",
        "refresh_token": refresh,
        "client_id": client_id,
    })
    if issued is None:
        return None
    if not issued["refresh_token"]:
        issued["refresh_token"] = refresh
    _store(
        session_id,
        server,
        issued,
        endpoint,
        client_id,
        record.get("resource") or "",
        user_id,
    )
    return issued


def _store(
    session_id: str,
    server: str,
    issued: dict,
    token_endpoint: str,
    client_id: str,
    resource: str,
    user_id: str | None = None,
) -> None:
    with _lock(user_id or session_id, server):
        _write(session_id, server, {
            "access_token": issued["access_token"],
            "refresh_token": issued.get("refresh_token") or "",
            "expires_at": int(issued.get("expires_at") or 0),
            "token_endpoint": token_endpoint,
            "client_id": client_id,
            "resource": resource,
        }, user_id)


def _endpoint(mcp_url: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    return endpoint_for(mcp_url, value.strip())


def _open(request: urllib.request.Request, timeout: float):
    """Loopback OAuth stays on this machine even when the process has a proxy."""
    host = (urllib.parse.urlsplit(request.full_url).hostname or "").lower()
    if host in _LOOPBACK:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with _open(request, 20) as response:
        body = json.loads(response.read().decode())
    if not isinstance(body, dict):
        raise RuntimeError(f"oauth metadata was not an object: {url}")
    return body


def _post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with _open(request, 20) as response:
        body = json.loads(response.read().decode())
    if not isinstance(body, dict):
        raise RuntimeError(f"oauth registration was not an object: {url}")
    return body


def _response_expiry(body: dict) -> int:
    expires_at = body.get("expires_at")
    if isinstance(expires_at, (int, float)) and expires_at > 0:
        return int(expires_at)
    expires_in = body.get("expires_in")
    if isinstance(expires_in, (int, float)) and expires_in > 0:
        return int(time.time()) + int(expires_in)
    return 0


def _current(record: dict) -> bool:
    expires_at = int(record.get("expires_at") or 0)
    if expires_at <= 0:
        return True
    return time.time() < expires_at - _SKEW_SECONDS


def _empty_record() -> dict:
    return {
        "access_token": "",
        "refresh_token": "",
        "expires_at": 0,
        "token_endpoint": "",
        "client_id": "",
        "resource": "",
    }


def _normalize(data) -> dict:
    if isinstance(data, str):
        return {**_empty_record(), "access_token": data}
    if not isinstance(data, dict):
        return _empty_record()
    expires_at = data.get("expires_at") or 0
    try:
        expires_at = int(expires_at)
    except (TypeError, ValueError):
        expires_at = 0
    return {
        "access_token": data.get("access_token") if isinstance(data.get("access_token"), str) else "",
        "refresh_token": data.get("refresh_token") if isinstance(data.get("refresh_token"), str) else "",
        "expires_at": expires_at,
        "token_endpoint": data.get("token_endpoint") if isinstance(data.get("token_endpoint"), str) else "",
        "client_id": data.get("client_id") if isinstance(data.get("client_id"), str) else "",
        "resource": data.get("resource") if isinstance(data.get("resource"), str) else "",
    }


def _load(session_id: str, server: str, user_id: str | None = None) -> dict:
    """User token, then the shared server token, then the session file.

    A token the user passed replaces the shared one. A personal server with
    no token does not borrow the shared secret for its own URL.
    """
    if user_id and mcp_token_store.configured():
        record = mcp_token_store.load(user_id, server)
        if record:
            return _normalize(record)
    if user_id and mcp_server_store.configured():
        # A personal server with no credential must not borrow the shared one.
        if mcp_server_store.get(user_id, server):
            return _empty_record()
    if mcp_token_store.configured():
        shared = mcp_token_store.load_shared(server)
        if shared:
            return _normalize(shared)
    path = _path(session_id, server)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    return _normalize(data)


def _write(
    session_id: str,
    server: str,
    record: dict,
    user_id: str | None = None,
) -> None:
    if user_id and mcp_token_store.configured():
        mcp_token_store.save(user_id, server, record)
        return
    path = _path(session_id, server)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _path(session_id: str, server: str) -> Path:
    return ROOT / session_id / f"{server}.json"


def _lock(session_id: str, server: str) -> threading.RLock:
    with _guard:
        return _locks.setdefault((session_id, server), threading.RLock())


def _safe(value: str) -> bool:
    return _ID_RE.fullmatch(value or "") is not None
