#!/usr/bin/env bash
# Score preds with swebench 5.x (prebuilt images + per-instance eval_script/log_parser; supports SWE-bench M test).
#   PREDS=preds.json RUN_ID=X SPLIT=dev|test WORKERS=8 bash eval_only5.sh
# Containers are reached through DOCKER_HOST (your own docker or podman API socket). If DOCKER_HOST is unset and
# podman is installed, a rootless podman API service is started on a private socket, with offline evaluation
# containers (netns=none) and pids_limit=0 so jest/karma workers do not fail with EAGAIN. Otherwise the docker
# default socket is used. No root access is needed.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${PREDS:?}" "${RUN_ID:?}"
WORKERS="${WORKERS:-8}"
SPLIT="${SPLIT:-test}"
DATA_JSON="${DATA_JSON:-$PWD/data/mm_$SPLIT.json}"
PYBIN="${PYBIN5:-$PWD/.venv-swb5/bin/python}"

if [ -z "${DOCKER_HOST:-}" ] && command -v podman >/dev/null 2>&1; then
  SOCK_DIR="${XDG_RUNTIME_DIR:-/tmp/seer-$(id -u)}/seer-podman"
  mkdir -p -m 700 "$SOCK_DIR"
  [ -O "$SOCK_DIR" ] || { echo "refusing to use $SOCK_DIR: not owned by $(id -un)" >&2; exit 1; }
  printf '[containers]\nnetns = "none"\npids_limit = 0\n' > "$SOCK_DIR/containers.conf"
  SOCK="$SOCK_DIR/podman.sock"
  if [ ! -S "$SOCK" ]; then
    CONTAINERS_CONF="$SOCK_DIR/containers.conf" setsid podman system service --time=0 "unix://$SOCK" \
      >"$SOCK_DIR/service.log" 2>&1 < /dev/null &
    for _ in $(seq 40); do [ -S "$SOCK" ] && break; sleep 0.5; done
  fi
  export DOCKER_HOST="unix://$SOCK"
  # swebench shells out to the `docker` CLI for container cleanup; route it to the same podman service.
  SHIM_DIR="$SOCK_DIR/bin"; mkdir -p "$SHIM_DIR"
  printf '#!/bin/sh\nexec podman --url %s "$@"\n' "$DOCKER_HOST" > "$SHIM_DIR/docker"; chmod 700 "$SHIM_DIR/docker"
  export PATH="$SHIM_DIR:$PATH"
fi

mapfile -t IDS < <("$PYBIN" -c "import json,sys;print('\n'.join(k for k,v in json.load(open(sys.argv[1])).items() if (v.get('model_patch') or '').strip()))" "$PREDS")
echo "==> scoring ${#IDS[@]} non-empty predictions from $PREDS as $RUN_ID (swebench 5, DOCKER_HOST=${DOCKER_HOST:-default})"
HF_HUB_OFFLINE=1 "$PYBIN" -m swebench.harness.run_evaluation \
  --dataset_name "$DATA_JSON" --split "$SPLIT" \
  --predictions_path "$PREDS" --instance_ids "${IDS[@]}" \
  --run_id "$RUN_ID" --max_workers "$WORKERS"
ls -1t ./*."$RUN_ID".json 2>/dev/null | head -1
