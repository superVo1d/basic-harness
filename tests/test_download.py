"""Saving an image into the session workspace and reading it back."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import errno
import json
import os
import ssl
import urllib.error
from io import BytesIO
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from agent.registry import call_tool
from agent.tools.files import download_file, host_visible_url
from agent.tools.vision_analyze import _VISION_EDGE, _data_url, _fit_vision, _local_bytes
from agent.workspace import set_current_session, workspace_path
from PIL import Image
import agent.tools  # noqa: F401


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _Images(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/pic.png":
            body = PNG
            kind = "image/png"
        elif self.path == "/note.txt":
            body = b"hello"
            kind = "text/plain"
        elif self.path == "/mislabeled.png":
            body = b"\xff\xd8\xff" + b"\x00" * 16
            kind = "image/jpeg"
        else:
            body = b"x" * 32
            kind = "application/octet-stream"
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        patcher = patch("agent.workspace.BASE_PATH", Path(self._dir.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        gateway = patch.dict(os.environ, {"MCP_HOST_GATEWAY": ""})
        gateway.start()
        self.addCleanup(gateway.stop)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Images)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.addCleanup(self._server.shutdown)
        self.addCleanup(self._server.server_close)
        host, port = self._server.server_address
        self._url = f"http://{host}:{port}"
        set_current_session("pics")

    def test_saves_a_png_and_vision_can_read_it(self):
        saved = json.loads(download_file(
            {"session_id": "pics"}, f"{self._url}/pic.png", "images/ref.png",
        ))
        self.assertEqual(saved["path"], "images/ref.png")
        self.assertEqual(saved["media_type"], "image/png")
        self.assertEqual((workspace_path("pics") / "images" /
                         "ref.png").read_bytes(), PNG)
        self.assertTrue(_data_url(_local_bytes("images/ref.png")
                                  ).startswith("data:image/png;base64,"))

    def test_rejects_a_non_image_and_a_bad_path(self):
        rejected = json.loads(call_tool(
            "download_file",
            {"url": f"{self._url}/note.txt", "path": "images/ref.png"},
            {"session_id": "pics"},
        ))
        self.assertIn("error", rejected)
        self.assertFalse((workspace_path("pics") / "images" / "ref.png").exists())
        escaped = json.loads(download_file(
            {"session_id": "pics"}, f"{self._url}/pic.png", "../ref.png",
        ))
        self.assertIn("error", escaped)

    def test_rejects_an_oversized_body(self):
        with patch("agent.tools.files._MAX_IMAGE", 8):
            payload = json.loads(download_file(
                {"session_id": "pics"}, f"{self._url}/big", "images/ref.png",
            ))
        self.assertIn("15MB", payload["error"])

    def test_jpeg_bytes_under_a_png_name_are_saved_as_jpg(self):
        saved = json.loads(download_file(
            {"session_id": "pics"}, f"{self._url}/mislabeled.png", "images/shot.png",
        ))
        self.assertEqual(saved["path"], "images/shot.jpg")
        self.assertEqual(saved["media_type"], "image/jpeg")
        self.assertTrue((workspace_path("pics") / "images" / "shot.jpg").is_file())
        self.assertFalse((workspace_path("pics") / "images" / "shot.png").exists())

    def test_vision_uses_the_call_session_and_skips_bad_sources(self):
        from agent.inference import ModelResponse

        download_file({"session_id": "pics"}, f"{self._url}/pic.png", "images/ref.png")
        set_current_session("default")
        absolute = str((workspace_path("pics") / "images" / "ref.png").resolve())
        seen = {}

        def fake(messages):
            seen["images"] = sum(
                1 for part in messages[0]["content"] if part.get("type") == "image_url"
            )
            return ModelResponse(
                output_text="a car",
                message={"role": "assistant", "content": "a car"},
                usage={},
            )

        with patch("agent.tools.vision_analyze.call_vqa_model", side_effect=fake):
            payload = json.loads(call_tool(
                "vision_analyze",
                {
                    "question": "car?",
                    "sources": [
                        "images/ref.png",
                        absolute,
                        "images/missing.png",
                        f"{self._url}/note.txt",
                    ],
                },
                {"session_id": "pics"},
            ))
        self.assertEqual(payload["response"], "a car")
        self.assertEqual(seen["images"], 2)
        self.assertEqual(len(payload["failures"]), 2)


class VisionResizeTests(unittest.TestCase):
    def test_long_side_over_1024_is_scaled_down(self):
        source = BytesIO()
        Image.new("RGB", (2000, 1000), (10, 20, 30)).save(source, format="PNG")
        fitted = _fit_vision(source.getvalue())
        with Image.open(BytesIO(fitted)) as image:
            self.assertEqual(image.size, (_VISION_EDGE, 512))
        self.assertTrue(_data_url(source.getvalue()).startswith(
            "data:image/jpeg;base64,"))

    def test_a_smaller_picture_is_left_unchanged(self):
        source = BytesIO()
        Image.new("RGB", (400, 300), (1, 2, 3)).save(source, format="PNG")
        original = source.getvalue()
        self.assertEqual(_fit_vision(original), original)
        payload = _data_url(original).split(",", 1)[1]
        self.assertEqual(base64.b64decode(payload), original)


class _Chunks:
    def __init__(self, data: bytes):
        self._data = data

    def read(self, size):
        if not self._data:
            return b""
        chunk = self._data[:size]
        self._data = self._data[size:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Opener:
    def __init__(self, steps):
        self.steps = list(steps)
        self.urls = []

    def open(self, request, timeout=None):
        self.urls.append(request.full_url)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return _Chunks(step)


class HostVisibleUrlTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        patcher = patch("agent.workspace.BASE_PATH", Path(self._dir.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _gateway(self, value: str):
        settings = patch("agent.tools.files.Settings")
        started = settings.start()
        self.addCleanup(settings.stop)
        started.return_value.mcp_host_gateway = value

    def test_gateway_replaces_container_hosts(self):
        self._gateway("gateway.internal")
        cases = {
            "https://host.docker.internal:8443/static/a.png?x=1":
                "https://gateway.internal:8443/static/a.png?x=1",
            "http://127.0.0.1/img.png": "http://gateway.internal/img.png",
            "https://localhost/a": "https://gateway.internal/a",
            "http://[::1]:9/a?b=2": "http://gateway.internal:9/a?b=2",
            "https://user:pass@localhost:8443/a/b?x=1#frag":
                "https://user:pass@gateway.internal:8443/a/b?x=1#frag",
            "https://example.com/a": "https://example.com/a",
        }
        for source, expected in cases.items():
            self.assertEqual(host_visible_url(source), expected, source)

    def test_empty_gateway_leaves_the_url(self):
        self._gateway("  ")
        url = "https://127.0.0.1/a"
        self.assertEqual(host_visible_url(url), url)

    def test_https_refused_retries_http_once(self):
        self._gateway("gateway.internal")
        refused = urllib.error.URLError(
            ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
        )
        opener = _Opener([refused, PNG])
        with patch(
            "agent.tools.files.urllib.request.build_opener", return_value=opener
        ):
            saved = json.loads(download_file(
                {"session_id": "pics"},
                "https://host.docker.internal/static/a.png?x=1",
                "images/ref.png",
            ))
        self.assertEqual(opener.urls, [
            "https://gateway.internal/static/a.png?x=1",
            "http://gateway.internal/static/a.png?x=1",
        ])
        self.assertEqual(saved["media_type"], "image/png")

    def test_other_fetch_errors_are_not_retried(self):
        self._gateway("")
        tls = urllib.error.URLError(ssl.SSLCertVerificationError(1, "self signed"))
        timeout = urllib.error.URLError(TimeoutError("timed out"))
        missing = urllib.error.HTTPError(
            "https://example.com/a.png", 404, "missing", None, None
        )
        linux_refused = urllib.error.URLError(OSError(111, "Connection refused"))
        for failure, retried in (
            (tls, False),
            (timeout, False),
            (missing, False),
            (linux_refused, True),
        ):
            opener = _Opener([failure, PNG])
            with patch(
                "agent.tools.files.urllib.request.build_opener", return_value=opener
            ):
                payload = json.loads(download_file(
                    {"session_id": "pics"},
                    "https://example.com/a.png",
                    "images/ref.png",
                ))
            if retried:
                self.assertEqual(opener.urls, [
                    "https://example.com/a.png",
                    "http://example.com/a.png",
                ])
                self.assertEqual(payload.get("media_type"), "image/png")
            else:
                self.assertEqual(opener.urls, ["https://example.com/a.png"])
                self.assertIn("error", payload)


class _Remote:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self.content = self
        self._body = body

    async def read(self, size):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    def __init__(self, steps):
        self.steps = list(steps)
        self.urls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, url):
        self.urls.append(url)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


class VisionFetchTests(unittest.IsolatedAsyncioTestCase):
    async def test_https_refused_retries_http(self):
        from aiohttp import ClientConnectorError

        from agent.tools.vision_analyze import _remote_bytes

        class _Key:
            host = "gateway.internal"
            port = 443
            ssl = True

        refused = ClientConnectorError(
            _Key(), ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
        )
        session = _Session([refused, _Remote(200, PNG)])
        with patch("agent.tools.files.Settings") as settings, patch(
            "agent.tools.vision_analyze.aiohttp.ClientSession",
            lambda *args, **kwargs: session,
        ):
            settings.return_value.mcp_host_gateway = "gateway.internal"
            data = await _remote_bytes(
                "https://host.docker.internal/static/a.png?x=1"
            )
        self.assertEqual(data, PNG)
        self.assertEqual(session.urls, [
            "https://gateway.internal/static/a.png?x=1",
            "http://gateway.internal/static/a.png?x=1",
        ])

    async def test_http_status_and_tls_are_not_retried(self):
        from agent.tools.vision_analyze import _remote_bytes

        session = _Session([_Remote(404, b"no")])
        with patch("agent.tools.files.Settings") as settings, patch(
            "agent.tools.vision_analyze.aiohttp.ClientSession",
            lambda *args, **kwargs: session,
        ):
            settings.return_value.mcp_host_gateway = ""
            with self.assertRaises(ValueError):
                await _remote_bytes("https://cdn.example/a.png")
        self.assertEqual(session.urls, ["https://cdn.example/a.png"])

        tls = ssl.SSLCertVerificationError(1, "self signed")
        session = _Session([tls, _Remote(200, PNG)])
        with patch("agent.tools.files.Settings") as settings, patch(
            "agent.tools.vision_analyze.aiohttp.ClientSession",
            lambda *args, **kwargs: session,
        ):
            settings.return_value.mcp_host_gateway = ""
            with self.assertRaises(ssl.SSLCertVerificationError):
                await _remote_bytes("https://cdn.example/a.png")
        self.assertEqual(session.urls, ["https://cdn.example/a.png"])
