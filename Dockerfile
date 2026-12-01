FROM ghcr.io/astral-sh/uv:0.13.5 AS uv
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 bubblewrap util-linux \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
COPY agent ./agent
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh

RUN uv sync --locked --no-dev --no-editable \
    && mkdir -p /app/data /app/logs /app/skills \
    && useradd --system --uid 10001 --home-dir /app agent \
    && chown -R agent:agent /app/data /app/logs \
    && chmod +x /usr/local/bin/entrypoint.sh

USER agent

EXPOSE 8642

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "agent.server", "--host", "0.0.0.0", "--port", "8642"]
