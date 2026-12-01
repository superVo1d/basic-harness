"""Request body validators shared by the route modules."""

from __future__ import annotations


from agent.http.common import ID_RE, error, text


def bounded(raw, default: int, upper: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit and offset must be integers") from exc
    if value < 0 or value > upper:
        raise ValueError("limit or offset is out of range")
    return value


def check_id(value: str):
    if ID_RE.fullmatch(value or "") is None:
        return "", error("Invalid session ID", 400)
    return value, None


def title(value, *, required: bool):
    if value is None and not required:
        return None, None
    if not isinstance(value, str):
        return None, error("title must be a string", 400)
    cleaned = value.strip()
    if len(cleaned) > 200:
        return None, error("title is too long", 400)
    return cleaned or None, None


def mcp(value):
    if value is None:
        return None, None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None, error("mcp must be an array of server names", 400)
    return value, None


def mcp_url(value):
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, error("url must be a string", 400)
    cleaned = value.strip()
    if not cleaned.startswith(("http://", "https://")):
        return None, error("url must be http(s)", 400)
    return cleaned, None


def history(raw):
    if not isinstance(raw, list):
        return None, error("conversation_history must be an array", 400)
    rows = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            return None, error(f"messages[{index}] must be an object", 400)
        role = item.get("role")
        if role not in ("user", "assistant", "tool"):
            continue
        content = item.get("content")
        row = {
            "role": role,
            "content": content if isinstance(content, str) else text(content),
        }
        if role == "assistant" and isinstance(item.get("tool_calls"), list):
            row["tool_calls"] = item["tool_calls"]
        if role == "tool" and item.get("tool_call_id"):
            row["tool_call_id"] = item["tool_call_id"]
        rows.append(row)
    return rows, None


def input_text(raw):
    if not isinstance(raw, str) or not raw.strip():
        return None, error("input must be a non-empty string", 400)
    return raw, None


def last_text(raw) -> str:
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return ""
    parts = []
    for item in raw:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            if isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item.get("content"), str):
                parts.append(item["content"])
    return "\n".join(part for part in parts if part)
