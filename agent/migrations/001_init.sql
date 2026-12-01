-- Users, opaque API keys, encrypted MCP tokens, sessions and transcripts.

CREATE TABLE IF NOT EXISTS users (
    id text PRIMARY KEY,
    login text NOT NULL UNIQUE,
    display_name text NOT NULL DEFAULT '',
    role text NOT NULL DEFAULT 'user',
    is_default boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now(),
    disabled_at timestamptz
);

-- At most one default user. Deployment bootstrap creates it once.
CREATE UNIQUE INDEX IF NOT EXISTS users_one_default
    ON users (is_default) WHERE is_default;

CREATE TABLE IF NOT EXISTS api_keys (
    id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    key_hash text NOT NULL UNIQUE,
    prefix text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    last_used_at timestamptz,
    revoked_at timestamptz
);

CREATE INDEX IF NOT EXISTS api_keys_user ON api_keys (user_id);

CREATE TABLE IF NOT EXISTS mcp_tokens (
    id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    server text NOT NULL,
    ciphertext bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, server)
);

CREATE TABLE IF NOT EXISTS sessions (
    id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title text,
    parent_id text REFERENCES sessions (id) ON DELETE CASCADE,
    role text NOT NULL DEFAULT 'main',
    delegation_depth integer NOT NULL DEFAULT 0,
    goal text,
    mcp jsonb,
    summary text,
    summary_upto integer NOT NULL DEFAULT 0,
    last_input_tokens integer,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS sessions_user_created
    ON sessions (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    session_id text NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    seq bigint NOT NULL,
    role text NOT NULL,
    content text NOT NULL DEFAULT '',
    tool_calls jsonb NOT NULL DEFAULT '[]'::jsonb,
    tool_call_id text,
    skills_note text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, seq)
);

CREATE INDEX IF NOT EXISTS messages_session_seq ON messages (session_id, seq);
