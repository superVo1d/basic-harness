-- Static MCP tokens live in mcp_tokens, next to OAuth records. A shared
-- server's token has a null user_id. An existing user token wins over the
-- copy, because that row is the one the handshake already reads.

ALTER TABLE mcp_tokens ALTER COLUMN user_id DROP NOT NULL;

ALTER TABLE mcp_tokens DROP CONSTRAINT IF EXISTS mcp_tokens_user_id_server_key;

CREATE UNIQUE INDEX IF NOT EXISTS mcp_tokens_user_server
    ON mcp_tokens (user_id, server)
    WHERE user_id IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS mcp_tokens_shared_server
    ON mcp_tokens (server)
    WHERE user_id IS NULL;

INSERT INTO mcp_tokens (id, user_id, server, ciphertext)
SELECT replace(gen_random_uuid()::text, '-', ''), user_id, name, token_ciphertext
FROM mcp_servers
WHERE user_id IS NOT NULL AND token_ciphertext IS NOT NULL
ON CONFLICT (user_id, server) WHERE user_id IS NOT NULL DO NOTHING;

INSERT INTO mcp_tokens (id, user_id, server, ciphertext)
SELECT replace(gen_random_uuid()::text, '-', ''), NULL, name, token_ciphertext
FROM mcp_servers
WHERE user_id IS NULL AND token_ciphertext IS NOT NULL
ON CONFLICT (server) WHERE user_id IS NULL DO NOTHING;

ALTER TABLE mcp_servers DROP COLUMN token_ciphertext;
