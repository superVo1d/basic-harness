"""Application configuration.

Values come from the environment or ``.env``. Every secret may also be mounted
as a Docker secret: set ``<NAME>_FILE`` to a file path, or place the file in
``SECRETS_DIR`` (default ``/run/secrets``) under the lower-case setting name.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_PATH = Path(__file__).parent.parent


class Settings(BaseSettings):
    """Application settings."""

    base_path: Path = BASE_PATH
    tavily_api_key: str | None = None
    openai_api_key: str = ""
    openai_base_url: str = ""
    # Outbound proxy for the model API, e.g. socks5://user:pass@host:1080.
    # Some networks reach the model only through it; empty calls go direct.
    proxy_url: str = ""
    agent_model: str = "deepseek/deepseek-v4.1-flash"
    vision_model: str = "deepseek/deepseek-v4.1-flash"
    agent_temperature: float | None = None
    agent_top_p: float | None = None
    agent_top_k: int | None = None
    agent_presence_penalty: float | None = None
    agent_repeat_penalty: float | None = None
    agent_reasoning_effort: str | None = None
    max_context_size: int = 1_000_000
    protect_last_n: int = 10

    # Bearer token every client request must carry. Empty disables the check (local dev).
    api_token: str = ""
    # Session attachments: bytes allowed per file and files allowed per request.
    attachment_max_bytes: int = 25 * 1024 * 1024
    attachment_max_files: int = 10

    # Code execution sandbox: "auto" picks seatbelt on macOS and bubblewrap on
    # Linux; "none" disables execute_code entirely. A backend whose namespace
    # probe fails is not offered.
    sandbox_backend: str = "auto"
    # Per-cell ceilings applied with prlimit. 0 disables that limit.
    sandbox_memory_mb: int = 0
    sandbox_cpu_seconds: int = 0

    # Hostname a container uses to reach services registered as loopback. Empty
    # leaves loopback MCP URLs untouched (agent and service share a host/network).
    mcp_host_gateway: str = ""
    # Public origin for artifact links. Empty keeps download_url root-relative.
    artifact_base_url: str = ""

    # Postgres. Empty keeps the file-backed single-user mode.
    database_url: str = ""
    db_pool_min: int = 1
    # Size of the async API pool. Worker threads use a second pool of this size.
    db_pool_max: int = 10
    # Turns running at once, parents and subagents together. A newer message
    # on a session that is already running still replaces that turn.
    max_concurrent_turns: int = Field(default=16, ge=1)
    # How many of those turns may be subagents, and the size of their pool.
    max_subagent_workers: int = Field(default=8, ge=1)
    # Directory where Docker secrets are mounted.
    secrets_dir: Path = Path("/run/secrets")

    # Opaque API keys are stored as HMAC-SHA256(pepper, key).
    api_key_pepper: str = ""
    # Fernet key for per-user MCP tokens. Generate with:
    #   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    mcp_token_key: str = ""
    # Deployment bootstrap. The default user always exists when Postgres is used.
    default_user_login: str = "default"
    default_user_key: str = ""
    # With Postgres configured, anonymous requests reach the default user only
    # when this is explicitly enabled. Local file mode ignores it.
    allow_anonymous: bool = False

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def _read_secret_files(self) -> "Settings":
        """A secret file fills a value only when ``.env`` leaves it empty."""
        for name in (
            "tavily_api_key",
            "openai_api_key",
            "proxy_url",
            "api_token",
            "database_url",
            "api_key_pepper",
            "mcp_token_key",
            "default_user_key",
        ):
            if getattr(self, name):
                continue
            value = _secret_from_file(name, self.secrets_dir)
            if value:
                setattr(self, name, value)
        return self


def _secret_from_file(name: str, directory: Path) -> str:
    """Read ``<NAME>_FILE`` or ``<secrets_dir>/<name>`` without leaking the value."""
    candidates = []
    explicit = os.environ.get(f"{name.upper()}_FILE")
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(directory / name)
    for path in candidates:
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
    return ""
