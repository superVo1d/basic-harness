-- A shared MCP server belongs to the deployment. Its user_id is null and its
-- token stays in token_ciphertext, encrypted the same way as a user's token.

ALTER TABLE mcp_servers ALTER COLUMN user_id DROP NOT NULL;

ALTER TABLE mcp_servers DROP CONSTRAINT IF EXISTS mcp_servers_user_id_name_key;

CREATE UNIQUE INDEX IF NOT EXISTS mcp_servers_user_name
    ON mcp_servers (user_id, name)
    WHERE user_id IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS mcp_servers_shared_name
    ON mcp_servers (name)
    WHERE user_id IS NULL;
