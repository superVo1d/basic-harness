#!/bin/sh
set -eu

: "${DEPLOY_USER:?Set DEPLOY_USER}" "${DEPLOY_HOST:?Set DEPLOY_HOST}"
: "${DEPLOY_DIR:?Set DEPLOY_DIR}" "${RELEASE_IMAGE:?Build the image first}"
: "${SSH_PRIVATE_KEY:?Set SSH_PRIVATE_KEY as a file variable}"
: "${SSH_KNOWN_HOSTS:?Set SSH_KNOWN_HOSTS as a file variable}"

ssh_port=${DEPLOY_PORT:-22}
case "$DEPLOY_DIR" in
  /*) ;;
  *) echo "DEPLOY_DIR must be absolute" >&2; exit 2 ;;
esac
case "$DEPLOY_DIR" in
  *[!a-zA-Z0-9_./-]*) echo "Unsupported character in DEPLOY_DIR" >&2; exit 2 ;;
esac
case "$RELEASE_IMAGE" in
  *[!a-zA-Z0-9_./:@-]*) echo "Invalid release image reference" >&2; exit 2 ;;
esac
case "$CI_REGISTRY" in
  *[!a-zA-Z0-9_.:-]*) echo "Invalid registry host" >&2; exit 2 ;;
esac
case "$CI_REGISTRY_USER" in
  *[!a-zA-Z0-9_.@+-]*) echo "Invalid registry username" >&2; exit 2 ;;
esac

remote() {
  ssh -i "$SSH_PRIVATE_KEY" -p "$ssh_port" \
    -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes \
    -o "UserKnownHostsFile=$SSH_KNOWN_HOSTS" \
    -l "$DEPLOY_USER" -- "$DEPLOY_HOST" "$1"
}

tar -cf - docker-compose.yml deploy/nginx.conf |
  remote "cd '$DEPLOY_DIR' && tar -xf -"

printf '%s\n' "$CI_REGISTRY_PASSWORD" |
  remote "cd '$DEPLOY_DIR' && AGENT_IMAGE='$RELEASE_IMAGE' sh -eu -c '
    auth_dir=\$(mktemp -d)
    trap \"rm -rf \\\"\$auth_dir\\\"\" EXIT
    export DOCKER_CONFIG=\"\$auth_dir\"
    docker login --username \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"
    docker compose pull app
    docker compose up -d --no-build --wait --wait-timeout 240 app
    docker compose up -d --no-build --no-deps --force-recreate --wait --wait-timeout 45 nginx
  '"
