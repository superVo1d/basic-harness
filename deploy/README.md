# Deployment

The stack runs nginx, the agent app, and PostgreSQL. Nginx publishes port 80
by default. The app publishes port 8642 on loopback by default.

## Settings and secrets

Non-secret settings live in `.env` (copy `.env.example`):

```sh
cp .env.example .env
```

URLs stay in `.env`. The database URL keeps a `__POSTGRES_PASSWORD__`
placeholder; the container entrypoint replaces it with the password from
`secrets/postgres_password` at startup. Only the password is a secret.

Docker secrets are files under `secrets/`:

```sh
mkdir -p secrets
cp deploy/secrets.example/* secrets/
# Fill each file with a real value. Never commit secrets/.
```

Required files:

- `postgres_password` — the password used by the `db` service and the app's
  `DATABASE_URL`
- `api_key_pepper` — random string used to HMAC API keys
- `mcp_token_key` — Fernet key; generate with
  `.venv/bin/python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'`
  (the project venv already has `cryptography`; the system `python` may not)
- `default_user_key` — the first API key for the default admin user. This is
  the main secret for API calls.
- `tavily_api_key` — optional, for web search
- `openai_api_key` — model provider key (any OpenAI-compatible server)


Set `OPENAI_BASE_URL` in `.env` to the model endpoint reachable from the
container. Compose mounts `secrets/proxy_url` at `/run/secrets/proxy_url`.
The app sends model calls through that proxy when `PROXY_URL` is empty.

The application also reads `.env` for non-secret settings. A secret file fills
a value only when the matching `.env` variable is empty. Keep secrets out of
`.env`; put them in `secrets/`.

## Run

```sh
docker compose up --build -d
curl http://localhost/health
curl http://localhost/ready
```

Every API call needs `Authorization: Bearer <key>`:

```sh
curl -H "Authorization: Bearer $DEFAULT_USER_KEY" http://localhost/api/v1/sessions
```

Migrations run automatically at startup. The default user is created once and
receives `default_user_key`; if that secret is empty, a key is generated and
written to the container log once. Store it immediately.

## GitLab CI/CD

Merge requests run unit tests, apply the migrations to an isolated PostgreSQL
service, and check that the image builds. Pushes to `dev` and `main` also push
an image to the GitLab Container Registry. The deploy job pulls the image by
digest and waits for Docker Compose health checks. The `dev` job deploys
automatically. The `main` job requires a manual release.

Enable the project Container Registry and use a Linux GitLab runner that
supports rootless BuildKit. The runner and deployment host must use compatible
CPU architectures. [BuildKit runner setup](https://docs.gitlab.com/ci/docker/using_buildkit/)

Create these GitLab CI/CD variables separately with environment scopes `dev`
and `main`:

| Variable | Value |
| --- | --- |
| `DEPLOY_HOST` | SSH host name or address |
| `DEPLOY_USER` | SSH account with access to Docker |
| `DEPLOY_PORT` | Optional SSH port, defaults to 22 |
| `DEPLOY_DIR` | Existing absolute Compose project directory |
| `SSH_PRIVATE_KEY` | File variable containing the environment's deployment key |
| `SSH_KNOWN_HOSTS` | File variable with the verified SSH host key |

Protect the release branches and scope their deployment keys to the matching
environments. GitLab provides the temporary registry credentials. See the
[GitLab SSH setup](https://docs.gitlab.com/ci/jobs/ssh_keys/).

On each host, provide Docker with the system-installed Compose plugin, the
configured container runtime, the project directory, `.env`, and the
`secrets/` files. Compose mounts the secret files directly, so set host file
permissions that let the service users read the required files. Make
`data/users` writable by container UID 10001. Put the environment's shared
skill catalog under `skills/` to mount it read-only.

When both environments share a host, use separate deployment directories and
set distinct `COMPOSE_PROJECT_NAME`, `NGINX_PORT`, `APP_PORT`, `CLIENT_NETWORK`
and `AGENT_NETWORK` values in their `.env` files. Provision the two external
networks referenced by each environment before its first deploy. Keep the
existing Compose project name when taking over an existing installation so its
named volumes are reused.

The deploy job uploads only Compose and nginx configuration. It preserves
server-side settings, secrets and data. Back up PostgreSQL before releasing
schema changes.

## Code execution sandbox

`execute_code` runs Python in the session workspace. Two layers can confine it,
and they solve different problems:

1. **The container runtime** keeps the app off the host. The `app` service runs
   under the **gVisor** runtime (`runtime: ${SANDBOX_RUNTIME:-runsc}`), so a
   syscall escape hits gVisor instead of the host kernel.
2. **The sandbox backend** keeps executed code away from the app's own secrets
   and network. `SANDBOX_BACKEND` (`auto` by default) picks `sandbox-exec` on
   macOS or `bubblewrap` on Linux, and reports a backend only after a probe
   succeeds. Without it, gVisor alone does **not** stop a cell from reading
   `/run/secrets` or calling the model API — that is why the inner sandbox is
   kept, not replaced.

Install gVisor (runsc) on the Linux host once:

```sh
# https://gvisor.dev/docs/user_guide/install/
curl -fsSL https://gvisor.dev/archive.key | sudo gpg --dearmor -o /usr/share/keyrings/gvisor-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main" \
  | sudo tee /etc/apt/sources.list.d/gvisor.list >/dev/null
sudo apt-get update && sudo apt-get install -y runsc
sudo runsc install          # registers the runtime in /etc/docker/daemon.json
sudo systemctl restart docker
```

runsc is Linux-only. There is no gVisor for macOS, and Docker Desktop does not
provide the runtime. For local development on a Mac either run the agent
natively (it uses the macOS `sandbox-exec` backend) or, if you still want the
compose stack, set `SANDBOX_RUNTIME=runc` in `.env` so compose does not look for
`runsc`.

Check what the running container offers:

```sh
curl -H "Authorization: Bearer $DEFAULT_USER_KEY" http://localhost/ready
# {"status":"ok","database":"ok","sandbox":"bubblewrap"}
```

`sandbox` is `bubblewrap`, `seatbelt`, or `none`. `none` means `execute_code`
is hidden from the model — a host where no inner boundary exists should not
offer the tool.

If your `runsc` build cannot start bubblewrap (`sandbox: "none"` in `/ready`),
the cell would otherwise run with the app's secrets and network. Do not force it
with an unconfined backend; instead either run the agent natively on the host
(bubblewrap without a container) or move code execution into a separate,
network-less executor container.

Optional per-cell ceilings: `SANDBOX_MEMORY_MB` and `SANDBOX_CPU_SECONDS`
(0 disables a limit; applied with `prlimit`).

## Address mapping

Two settings keep URLs working whether the stack runs on one host, in
containers, or across machines:

- `MCP_HOST_GATEWAY` — hostname a container uses to reach services that were
  registered as loopback (`127.0.0.1`). Docker sets it to `host.docker.internal`.
  Leave it empty when the agent and the service share a host or network.
