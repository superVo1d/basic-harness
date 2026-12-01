"""HTTP server entrypoint."""

from __future__ import annotations

import argparse

from aiohttp import web

from agent.app import create_app
from agent.logging_setup import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8642)
    args = parser.parse_args()
    configure_logging()
    web.run_app(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
