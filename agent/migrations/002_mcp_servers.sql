-- Per-user MCP server registry. A client registers its own server URL and
-- token for a user; the harness no longer needs to know the client's name.

CREATE TABLE IF NOT EXISTS mcp_servers (
    id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    name text NOT NULL,
    url text NOT NULL,
    token_ciphertext bytea,
    enabled boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, name)
);

CREATE INDEX IF NOT EXISTS mcp_servers_user ON mcp_servers (user_id);
