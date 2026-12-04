"""Agent Vision tool."""

from __future__ import annotations
import base64
import json
import logging
from io import BytesIO
from typing import List

import aiohttp
from PIL import Image

from agent.inference import call_vqa_model
from agent.registry import tool
from agent.tools.files import (
    _MAX_IMAGE,
    _connection_refused,
    _http_fallback,
    _resolve,
    host_visible_url,
    image_mime,
)
from agent.utils import run_sync
from agent.workspace import current_session_id


logger = logging.getLogger(__name__)
_VISION_EDGE = 1024


VISION_ANALYZE_SCHEMA = {
    "type": "function",
    "name": "vision_analyze",
    "description": (
        "Look at images and answer a question about them. "
        "Each source is an http(s) URL or a path in the session workspace "
        "(the path returned by download_file, relative or absolute inside the workspace). "
        "A source that cannot be loaded is listed in failures; the rest are still answered. "
        "A picture whose long side is over 1024 pixels is scaled down to 1024 before the model sees it. "
        "host.docker.internal and loopback hosts are rewritten to the configured gateway."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "sources": {
                "type": "array",
                "items": {
                    "type": "string"
                }
            },
            "question": {
                "type": "string"
            }
        },
        "required": ["sources", "question"]
    }
}


def _is_remote(path: str) -> bool:
    return path.startswith("http://") or path.startswith("https://")


def _fit_vision(data: bytes) -> bytes:
    """Scale a picture so its long side is at most 1024. Smaller pictures stay."""
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            width, height = image.size
            longest = max(width, height)
            if longest <= _VISION_EDGE:
                return data
            scale = _VISION_EDGE / longest
            resized = image.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.Resampling.LANCZOS,
            )
            if resized.mode not in ("RGB", "L"):
                resized = resized.convert("RGB")
            buffer = BytesIO()
            resized.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()
    except Exception:
        return data


def _data_url(data: bytes) -> str:
    data = _fit_vision(data)
    mime = image_mime(data)
    if mime is None:
        raise ValueError("not a png, jpeg, webp, or gif")
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _local_bytes(path: str, session_id: str | None = None) -> bytes:
    target = _resolve(
        session_id if session_id is not None else current_session_id(), path)
    if target is None:
        raise ValueError("invalid path")
    if not target.is_file():
        raise ValueError(f"file not found: {path}")
    data = target.read_bytes()
    if len(data) > _MAX_IMAGE:
        raise ValueError("image is larger than 15MB")
    return data


async def _read_remote(url: str) -> bytes:
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status} for {url}")
            data = await response.content.read(_MAX_IMAGE + 1)
    if len(data) > _MAX_IMAGE:
        raise ValueError("image is larger than 15MB")
    return data


async def _remote_bytes(url: str) -> bytes:
    """GET url. One https connection-refused failure is retried over http."""
    url = host_visible_url(url)
    fallback = _http_fallback(url)
    try:
        return await _read_remote(url)
    except Exception as exc:
        if fallback is None or not _connection_refused(exc):
            raise
    return await _read_remote(fallback)


def _load(source: str, session_id: str) -> str:
    """Return a data URL. Local files are read on this thread, where the session is known."""
    try:
        data = run_sync(_remote_bytes(source)) if _is_remote(
            source) else _local_bytes(source, session_id)
        return _data_url(data)
    except Exception as e:
        raise ValueError(f"Error fetching image from {source}: {e}") from e


@tool(name="vision_analyze", schema=VISION_ANALYZE_SCHEMA)
def vision_analyze(ctx: dict, sources: List[str], question: str) -> str:
    """Analyze image."""
    session_id = (ctx or {}).get("session_id") or current_session_id()
    content = [{"type": "text", "text": question}]
    failures = []
    for source in sources:
        try:
            content.append({
                "type": "image_url",
                "image_url": {"url": _load(source, session_id)},
            })
        except Exception as e:
            failures.append({"source": source, "error": str(e)})
    if len(content) == 1:
        return json.dumps({
            "error": "no images could be loaded",
            "failures": failures,
        }, ensure_ascii=False)

    messages = [{"role": "user", "content": content}]

    try:
        response = call_vqa_model(messages=messages)
    except Exception as e:
        payload = {"error": str(e)}
        if failures:
            payload["failures"] = failures
        return json.dumps(payload, ensure_ascii=False)

    payload = {"response": response.output_text}
    if failures:
        payload["failures"] = failures
    return json.dumps(payload, ensure_ascii=False)
