#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
dc=(docker compose)
model_dir=$("${dc[@]}" config --format json | python3 -c 'import json,sys; print(next(v["source"] for v in json.load(sys.stdin)["services"]["inkling"]["volumes"] if v["target"] == "/models"))')
mkdir -p -- "$model_dir"
"${dc[@]}" build inkling
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf \
  -v "$model_dir:/weights" --entrypoint python3 inkling-local:tune4 \
  -c 'from huggingface_hub import snapshot_download; snapshot_download("thinkingmachines/Inkling-2-Mini", revision="ed40e7da625f594fc9c4990f5f66be24873c22d7", local_dir="/weights", token=False)'
