# Custom Agent loop

Install dependencies and the package (editable) first:
```
uv venv
uv pip install -e .
```

Run the agent:
```
python -m agent --session_id test
```

- `--session_id` is optional. Without it the latest saved session is resumed,
  or a new one is started when none exist.
- Type `/new` to start a fresh session, `exit` or `quit` to stop.
- A message may span several lines; finish it with an empty line.

## API server

```
python -m agent.server --host 0.0.0.0 --port 8642
```

### Session profiles

Create a personal profile with `POST /api/v1/profiles`:

```json
{
  "name": "CRM review",
  "instructions": "Report findings before changing any records.",
  "mcp": ["crm"],
  "skills": [{"name": "review", "origin": "shared"}]
}
```

- `GET /api/v1/profiles/resources` lists selectable MCP servers and shared and
  personal skills. MCP entries come from the shared `data/mcp.json` catalog
  and from the user's own servers. A personal server replaces a shared server
  of the same name. The profile `mcp` list keeps those names and excludes
  every other server. Omit the list on a session that has no profile to keep
  the whole catalog; an empty list keeps none. An admin registers a shared
  server with `PUT /api/v1/mcp-servers/{name}`. Its token is stored in
  `mcp_tokens` and is the credential for every user. A token passed for the
  user (`PUT /api/v1/users/{id}/mcp-tokens/{server}` or on the user's own
  server) replaces it for that user. The clear text is never returned.
- `GET /api/v1/profiles` lists your profiles. Use
  `GET`, `PUT`, or `DELETE /api/v1/profiles/{profile_id}` to read, replace, or
  delete one. `GET /api/v1/profiles/{profile_id}/preview` reports resolved and
  missing resources.
- Launch a new session with `POST /api/v1/sessions` and
  `{"profile_id":"…"}`. An optional title overrides the profile name. A
  missing resource blocks launch with `409`.

A session keeps a copy of the profile configuration and passes it to its
subagents. Empty selections mean no MCP servers or skills. Skill selection
includes the origin, so a personal override cannot replace a selected shared
skill. The selected resource definitions can still change in their respective
catalogs. Profile sessions can read selected skills. Use the skills API to
maintain the catalog.

### Queued follow-up requests

Use `/api/v1/sessions/{session_id}/queue` for an existing session. The API
accepts up to 32 waiting requests per session and runs them in submission order
after the active turn finishes.

| Method and path | Result |
| --- | --- |
| `POST /api/v1/sessions/{session_id}/queue` | Send `{"input":"Continue with the next step"}` with optional `instructions`. Returns `202` with `run_id`, `status: queued`, and a one-based `position`. A full queue returns `429`. |
| `GET /api/v1/sessions/{session_id}/queue` | Lists waiting requests with their input and current position. |
| `DELETE /api/v1/sessions/{session_id}/queue/{run_id}` | Cancels a waiting request. Returns `409` if it has already left the queue. |

Use `GET /api/v1/runs/{run_id}` for status and `GET /api/v1/runs/{run_id}/events`
for SSE. To stop a request after it starts, use
`POST /api/v1/runs/{run_id}/stop`. Queue state is held in the server process.
A restart discards waiting requests. Direct chat and run submissions retain
their interrupt behavior.

### Subagents

The `delegate_task` tool accepts a single `goal` with optional `context`, or a
`tasks` array with up to three independent tasks. It runs the batch in parallel
and returns each child's output and IDs to the parent. Each child has its own
transcript and workspace. Pass relevant text explicitly in `context`.
A parent can have up to three active children. Children cannot delegate and
use a maximum of twelve model calls per turn.

- `POST /api/v1/sessions/{session_id}/subagents` starts an independent child
  from `{"goal":"Review the findings","context":"Relevant facts"}` and returns
  `202` with the child `session_id` and `run_id`.
- `GET /api/v1/sessions/{session_id}/subagents` lists children, including
  `run_id` and `status` while the run record is available. It supports
  `limit` and `offset`.
- Use the child session's `/messages` endpoint for its transcript. The existing
  `/api/v1/runs/{run_id}`, `/events` and `/stop` endpoints expose status, SSE
  and cancellation.

Cancelling a parent turn also signals its tool-launched children to stop.
Client-launched children are independent. Session transcripts persist across
restarts. Run status and SSE replay use the existing in-memory retention.

### Client attachments

`POST /api/v1/sessions/{session_id}/attachments` takes `multipart/form-data`
(`files`) and stores them under the session workspace at
`data/workspaces/{session_id}/attachments/`. It answers with the stored files
and the `@file:` references to put in the next turn's text:

```json
{
  "attachments": [{"name": "brief.pdf", "path": "attachments/brief.pdf",
                   "bytes": 12345, "media_type": "application/pdf"}],
  "refs": ["@file:attachments/brief.pdf"]
}
```

The agent opens those paths with its own tools (`read_file`, `vision_analyze`).
Limits: `ATTACHMENT_MAX_BYTES` (25 MiB per file) and `ATTACHMENT_MAX_FILES`
(10 per request).

### Published artifacts

The agent can call `publish_artifact` with the relative path of a finished
workspace file. The tool takes a snapshot and returns its ID, name, size, and
a public `download_url`. Later edits to the workspace file leave the snapshot
intact. The user-facing answer shares that `download_url` only.

- `GET /artifacts/{session_id}/{artifact_id}/{filename}` opens the snapshot
  with no API key. The artifact id is 32 hex characters and the filename must
  match the stored name. Images (png, jpeg, gif, webp) are shown inline;
  other files download as attachments.
- Set `ARTIFACT_BASE_URL` to prefix that path with a public origin (a trailing
  slash is removed). When it is empty, `download_url` stays root-relative.
- `GET /api/v1/sessions/{session_id}/artifacts` lists published files for the
  session owner.
- `GET /api/v1/sessions/{session_id}/artifacts/{artifact_id}` downloads a file
  as an attachment. Both API endpoints use the session's access rules.
- Deleting the session removes its published files.

### Code execution

`execute_code` runs Python under an OS sandbox. `SANDBOX_BACKEND` (`auto` by
default) picks `sandbox-exec` on macOS and `bubblewrap` on Linux; a backend
whose probe fails is not offered. In Docker the app runs under the gVisor
runtime and the sandbox is the inner boundary around executed code. Optional
per-cell ceilings: `SANDBOX_MEMORY_MB`, `SANDBOX_CPU_SECONDS`. See
`deploy/README.md` for the Docker requirements and `curl /ready` for the
active backend.

### Address mapping

- `MCP_HOST_GATEWAY` — hostname a container uses to reach loopback MCP URLs
  (Docker sets `host.docker.internal`); empty disables the rewrite.

### Auth

In Postgres mode every API call needs `Authorization: Bearer <key>`. The
bootstrap key is `DEFAULT_USER_KEY`.
The user key is issued once and stored in `secrets/default_user_key`.

In file mode (no `DATABASE_URL`) set `API_TOKEN` to require a bearer token on
the attachments endpoint. An empty `API_TOKEN` disables the check (local
development).
