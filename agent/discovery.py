"""Deferred MCP tools. The model keeps built-in schemas and loads the rest on demand.

`tool_search` ranks the catalog, `tool_describe` returns full schemas, and
`tool_call` runs the chosen tools. A short name-and-description listing sits
in the search tool so a small catalog stays visible without its JSON schemas.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import math
import re
from typing import Any


logger = logging.getLogger(__name__)

TOOL_SEARCH = "tool_search"
TOOL_DESCRIBE = "tool_describe"
TOOL_CALL = "tool_call"
BRIDGE_NAMES = frozenset({TOOL_SEARCH, TOOL_DESCRIBE, TOOL_CALL})

_DEFAULT_LIMIT = 5
_MAX_LIMIT = 25
_MAX_QUERIES = 8
_MAX_NAMES = 20
_MAX_CALLS = 10
_LISTING_TOKENS = 4000
_CHARS_PER_TOKEN = 4
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_SENTENCE_END = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)[.!?](?=\s|$)")


@dataclass
class Entry:
    name: str
    description: str
    schema: dict
    server: str
    tokens: list[str] = field(default_factory=list)


def visible_tools(builtin: list[dict], deferred: list[dict]) -> list[dict]:
    """Schemas for one model call. MCP tools become the three bridge tools."""
    eager = [tool for tool in builtin if _tool_name(tool) not in BRIDGE_NAMES]
    catalog = _catalog(deferred)
    if not catalog:
        return eager
    listing, form = _listing(catalog, _LISTING_TOKENS)
    logger.info(
        "tool search: %d built-in tools, %d deferred, listing %s",
        len(eager), len(catalog), form,
    )
    return [*eager, *_bridge(len(catalog), listing, form)]


def dispatch(name: str, arguments: dict, deferred: list[dict], session_id: str, cancel=None) -> str | None:
    """Run a bridge tool. None when `name` is not one of them."""
    if name == TOOL_SEARCH:
        return _search(arguments or {}, deferred)
    if name == TOOL_DESCRIBE:
        return _describe(arguments or {}, deferred)
    if name == TOOL_CALL:
        return _call(arguments or {}, deferred, session_id, cancel)
    return None


def shown_call(name: str, raw_args: str) -> tuple[str, str]:
    """Activity-feed label. A single `tool_call` entry shows the real tool."""
    if name != TOOL_CALL:
        return name, _preview(raw_args)
    try:
        data = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return name, _preview(raw_args)
    calls = data.get("calls") if isinstance(data, dict) else None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list) or not calls:
        return name, _preview(raw_args)
    if len(calls) == 1 and isinstance(calls[0], dict) and calls[0].get("name"):
        args = calls[0].get("arguments")
        text = args if isinstance(args, str) else json.dumps(
            args or {}, ensure_ascii=False)
        return str(calls[0]["name"]), _preview(text)
    names = [str(item.get("name"))
             for item in calls if isinstance(item, dict) and item.get("name")]
    return name, _preview(", ".join(names))


def _catalog(tools: list[dict]) -> list[Entry]:
    rows = []
    for tool in tools:
        name = _tool_name(tool)
        if not name or name in BRIDGE_NAMES:
            continue
        description = _tool_description(tool)
        server = name.split("__", 1)[0] if "__" in name else "other"
        rows.append(Entry(name, description, tool, server, _tokenize(
            _search_text(name, description, tool, server))))
    return rows


def _search(arguments: dict, deferred: list[dict]) -> str:
    queries, error = _string_list(arguments, "queries", _MAX_QUERIES, dedupe=False)
    if error:
        return error
    limit = _limit(arguments.get("limit"))
    catalog = _catalog(deferred)
    stats = _corpus(catalog)
    sources = _sources(catalog)
    results = []
    found: dict[str, dict] = {}
    for query in queries:
        hits = _rank(catalog, query, limit, stats)
        for hit in hits:
            found.setdefault(hit.name, _record(hit))
        group: dict[str, Any] = {"query": query, "matches": [hit.name for hit in hits]}
        if not group["matches"] and sources:
            group["available_sources"] = sources
            group["hint"] = (
                "No lexical match. The sources above are connected. "
                "Retry tool_search with the server name plus an action."
            )
        results.append(group)
    return json.dumps({
        "queries": queries,
        "total_available": len(catalog),
        "results": results,
        "tools": found,
    }, ensure_ascii=False)


def _describe(arguments: dict, deferred: list[dict]) -> str:
    names, error = _string_list(arguments, "names", _MAX_NAMES, dedupe=True)
    if error:
        return error
    by_name = {entry.name: entry for entry in _catalog(deferred)}
    tools = {}
    missing = []
    for name in names:
        entry = by_name.get(name)
        if entry is None:
            missing.append(name)
            continue
        tools[name] = {
            "description": entry.description,
            "parameters": _parameters(entry.schema),
        }
    payload: dict[str, Any] = {"tools": tools}
    if missing:
        payload["not_found"] = missing
        payload["hint"] = "Names in not_found are not available. Run tool_search again."
    return json.dumps(payload, ensure_ascii=False)


def _call(arguments: dict, deferred: list[dict], session_id: str, cancel=None) -> str:
    from agent.registry import call_tool

    ctx = {"session_id": session_id}
    if cancel is not None:
        ctx["cancel"] = cancel

    raw = arguments.get("calls")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = None
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        return json.dumps({"error": "calls is required and must be an array"}, ensure_ascii=False)
    if len(raw) > _MAX_CALLS:
        return json.dumps({"error": f"too many calls: {len(raw)} > max {_MAX_CALLS}"}, ensure_ascii=False)
    allowed = {entry.name for entry in _catalog(deferred)}
    results = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("name") or "").strip():
            results.append({"error": "each call needs a name"})
            continue
        name = str(item["name"]).strip()
        if name not in allowed:
            results.append({
                "name": name,
                "error": (
                    f"{name} is not in the deferred catalog. Run tool_search."
                ),
            })
            continue
        args = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        if isinstance(item.get("arguments"), str):
            try:
                parsed = json.loads(item["arguments"])
                args = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                results.append(
                    {"name": name, "error": "arguments must be a JSON object"})
                continue
        results.append({"name": name, "content": call_tool(name, args, ctx)})
    return json.dumps({"results": results}, ensure_ascii=False)


def _bridge(count: int, listing: str | None, form: str) -> list[dict]:
    description = (
        f"Search {count} additional tools that are loaded on demand. "
        "Send one keyword query per capability. Then tool_describe loads schemas "
        "and tool_call invokes. Tools already in your tool list need no search."
    )
    if listing and form == "groups":
        description += (
            "\n\nThe servers below are connected. Search here before saying a "
            "capability is unavailable.\n\n" + listing
        )
    elif listing:
        description += (
            "\n\nEvery tool listed below exists. Call tool_describe when you "
            "already see the exact name.\n\n" + listing
        )
    return [
        _schema(TOOL_SEARCH, description, {
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "description": "One keyword query per capability, searched together.",
            },
            "limit": {"type": "integer", "description": "Max matches per query. Default 5."},
        }, ["queries"]),
        _schema(TOOL_DESCRIBE, "Load full JSON schemas for deferred tools before calling them.", {
            "names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Exact tool names from tool_search or the catalog listing.",
            },
        }, ["names"]),
        _schema(TOOL_CALL, "Invoke deferred tools. calls is an array of {name, arguments}.", {
            "calls": {
                "type": "array",
                "description": "One entry per invocation. Results come back in the same order.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["name"],
                },
            },
        }, ["calls"]),
    ]


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }


def _listing(catalog: list[Entry], max_tokens: int) -> tuple[str | None, str]:
    groups: dict[str, list[tuple[str, str]]] = {}
    for entry in catalog:
        groups.setdefault(entry.server, []).append(
            (entry.name, _short(entry.description)))

    def render(modes: dict[str, str]) -> str:
        singles = []
        blocks = []
        for label in sorted(groups):
            tools = sorted(groups[label])
            mode = modes[label]
            if len(tools) == 1 and mode != "summary":
                name, desc = tools[0]
                singles.append(f"- {name}: {desc}" if mode ==
                               "full" and desc else f"- {name}")
                continue
            if mode == "summary":
                blocks.append(
                    f"{label} ({len(tools)} tools — names not listed; discover via `{
                        TOOL_SEARCH}`)"
                )
            elif mode == "names":
                blocks.append(f"{label} tools ({len(tools)}):\n" +
                              ", ".join(name for name, _ in tools))
            else:
                lines = [
                    f"- {name}: {desc}" if desc else f"- {name}" for name, desc in tools]
                blocks.append("\n".join([f"{label} tools ({len(tools)}):", *lines]))
        header = f"Deferred tool catalog (schemas via `{
            TOOL_DESCRIBE}`, invoke via `{TOOL_CALL}`):"
        return "\n".join([header, *singles, *blocks])

    def fits(text: str) -> bool:
        return math.ceil(len(text) / _CHARS_PER_TOKEN) <= max_tokens

    for mode in ("full", "names"):
        text = render({label: mode for label in groups})
        if fits(text):
            return text, mode
    summarized: set[str] = set()
    order = sorted(groups, key=lambda label: (-len(groups[label]), label))
    for label in order:
        summarized.add(label)
        for rest in ("full", "names"):
            modes = {item: "summary" if item in summarized else rest for item in groups}
            text = render(modes)
            if fits(text):
                form = "groups" if len(summarized) == len(groups) else "mixed"
                return text, form
    return None, "none"


def _rank(catalog: list[Entry], query: str, limit: int, stats) -> list[Entry]:
    tokens = _tokenize(query)
    if not tokens or limit <= 0:
        return []
    lengths, avg, freq, count = stats
    gate = max(tokens, key=lambda token: _idf(token, freq, count))
    answerable = {token for token in tokens if freq.get(token, 0)}
    needed = 1 if len(answerable) < 4 else math.ceil(len(answerable) * 0.5)
    exact = query.strip().lower()

    def admitted(entry: Entry) -> bool:
        if entry.name.lower() == exact:
            return True
        have = set(entry.tokens)
        return gate in have and sum(token in have for token in answerable) >= needed

    scored = []
    for index, entry in enumerate(catalog):
        if not admitted(entry):
            continue
        score = math.inf if entry.name.lower() == exact else _bm25(
            tokens, entry.tokens, lengths[index], avg, freq, count)
        scored.append((score, entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in scored[:limit]]


def _bm25(query: list[str], doc: list[str], length: int, avg: float, freq: dict, count: int) -> float:
    score = 0.0
    seen = Counter(doc)
    for token in query:
        df = freq.get(token, 0)
        tf = seen.get(token, 0)
        if not df or not tf:
            continue
        idf = _idf(token, freq, count)
        score += idf * tf * 2.5 / \
            (tf + 1.5 * (1 - 0.75 + 0.75 * length / max(avg, 1.0)))
    return score


def _idf(token: str, freq: dict, count: int) -> float:
    df = freq.get(token, 0)
    return math.log(1 + (count - df + 0.5) / (df + 0.5))


def _corpus(catalog: list[Entry]):
    lengths = [len(entry.tokens) for entry in catalog]
    avg = sum(lengths) / max(len(lengths), 1)
    freq = Counter(token for entry in catalog for token in set(entry.tokens))
    return lengths, avg, dict(freq), len(catalog)


def _sources(catalog: list[Entry]) -> list[dict]:
    counts = Counter(entry.server for entry in catalog)
    return [{"name": name, "tool_count": counts[name]} for name in sorted(counts)]


def _record(entry: Entry) -> dict:
    required = _parameters(entry.schema).get("required")
    names = [item for item in required if isinstance(
        item, str)] if isinstance(required, list) else []
    text = entry.description if len(
        entry.description) <= 500 else entry.description[:500] + "…"
    return {"source": entry.server, "description": text, "required": names[:32]}


def _search_text(name: str, description: str, tool: dict, server: str) -> str:
    words = re.sub(r"[_.:-]", " ", name)
    params = " ".join(_parameters(tool).get("properties") or {})
    extra = "" if server in words.split() else server
    return f"{words} {extra} {description} {params}"


def _tokenize(text: str) -> list[str]:
    return [_stem(token.lower()) for token in _TOKEN_RE.findall(text or "")]


def _stem(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def _short(description: str) -> str:
    text = " ".join((description or "").split())
    match = _SENTENCE_END.search(text)
    text = text[:match.end()] if match else text
    if len(text) <= 80:
        return text
    clipped = text[:80]
    clipped = clipped.rsplit(" ", 1)[0] if " " in clipped else clipped
    return clipped.rstrip(",;: ") + "…"


def _string_list(arguments: dict, key: str, cap: int, *, dedupe: bool) -> tuple[list[str] | None, str | None]:
    raw = arguments.get(key)
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return None, json.dumps({"error": f"{key} is required and must be an array of strings"}, ensure_ascii=False)
    values = []
    for item in raw:
        text = str(item or "").strip()
        if text and (not dedupe or text not in values):
            values.append(text)
    if not values:
        return None, json.dumps({"error": f"{key} must contain at least one string"}, ensure_ascii=False)
    if len(values) > cap:
        return None, json.dumps({"error": f"too many {key}: {len(values)} > max {cap}"}, ensure_ascii=False)
    return values, None


def _limit(value) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return _DEFAULT_LIMIT
    return min(_MAX_LIMIT, max(1, number))


def _tool_name(tool: dict) -> str:
    if tool.get("name"):
        return str(tool["name"])
    function = tool.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    return ""


def _tool_description(tool: dict) -> str:
    if "name" in tool:
        return str(tool.get("description") or "")
    function = tool.get("function")
    if isinstance(function, dict):
        return str(function.get("description") or "")
    return ""


def _parameters(tool: dict) -> dict:
    if "name" in tool and isinstance(tool.get("parameters"), dict):
        return tool["parameters"]
    function = tool.get("function")
    if isinstance(function, dict) and isinstance(function.get("parameters"), dict):
        return function["parameters"]
    return {"type": "object", "properties": {}}


def _preview(raw: str) -> str:
    text = " ".join((raw or "").split())
    if text in ("", "{}"):
        return ""
    return text if len(text) <= 80 else text[:77] + "..."
