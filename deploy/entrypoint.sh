#!/bin/sh
# Build the database URL from the non-secret template in .env and the
# password mounted as a Docker secret. The URL stays in .env; only the
# password lives under secrets/.
set -eu

if [ -n "${DATABASE_URL:-}" ] && [ -f /run/secrets/postgres_password ]; then
  DATABASE_URL="$(python -c '
import os
from pathlib import Path
from urllib.parse import quote

url = os.environ["DATABASE_URL"]
password = Path("/run/secrets/postgres_password").read_text(encoding="utf-8").strip()
print(url.replace("__POSTGRES_PASSWORD__", quote(password, safe="")))
')"
  export DATABASE_URL
fi

exec "$@"
