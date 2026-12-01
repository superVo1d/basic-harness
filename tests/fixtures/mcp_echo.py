"""Tiny stdio MCP server: one tool, echo, that returns the text and its pid."""

import json
import os
import sys


def read_message():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        key, _, value = line.decode().partition(":")
        headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length") or 0)
    if length <= 0:
        return None
    return json.loads(sys.stdin.buffer.read(length))


def write_message(payload):
    body = json.dumps(payload).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    sys.stdout.buffer.flush()


def main():
    while True:
        message = read_message()
        if message is None:
            break
        if "id" not in message:
            continue
        method = message.get("method")
        mid = message["id"]
        if method == "initialize":
            write_message({
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "serverInfo": {"name": "demo", "version": "0"},
                },
            })
        elif method == "tools/list":
            write_message({
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "tools": [{
                        "name": "echo",
                        "description": "Echo text back with this process id",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }],
                },
            })
        elif method == "tools/call":
            text = ((message.get("params") or {}).get(
                "arguments") or {}).get("text", "")
            write_message({
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": f"{text}:{os.getpid()}"}],
                    "isError": False,
                },
            })
        else:
            write_message({
                "jsonrpc": "2.0",
                "id": mid,
                "error": {"code": -32601, "message": "unsupported"},
            })


if __name__ == "__main__":
    main()
