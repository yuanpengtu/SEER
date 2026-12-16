#!/bin/bash
# Generate predictions for one SEER configuration on SWE-bench Multimodal.
#
#   CONFIG=config/clean_multi_agent_visual_lookgate.yaml RUN_ID=visual SPLIT=test STEP_LIMIT=240 bash run_generation.sh
#
# Model access goes through any OpenAI-compatible endpoint:
#   OPENAI_COMPATIBLE_BASE_URL  base URL of the endpoint (e.g. http://localhost:8000/v1)
#   OPENAI_COMPATIBLE_API_KEY   API key for the endpoint
#   MSWEA_MODEL_NAME            model name as litellm expects it, e.g. openai/<model>
# The task containers run without network access; the agent never sees hidden tests or reference patches.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATASET="${DATASET:-$PWD/data/mm}"     # local copy of SWE-bench Multimodal (dev/test splits)
SUBSET="${SUBSET:-$DATASET}"
SPLIT="${SPLIT:-test}"
CONFIG="${CONFIG:-config/clean_multi_agent_visual_lookgate.yaml}"
N="${N:-100000}"
IDS="${IDS:-}"                         # optional space-separated instance ids
WORKERS="${WORKERS:-4}"
STEP_LIMIT="${STEP_LIMIT:-240}"
COST_LIMIT="${COST_LIMIT:-0}"
RUN_ID="${RUN_ID:-run_$(date +%Y%m%d_%H%M%S)}"
OUTDIR="${OUTDIR:-runs/$RUN_ID}"
CONTAINER_EXE="${CONTAINER_EXE:-docker}"   # docker or podman

export LITELLM_LOCAL_MODEL_COST_MAP=True MSWEA_COST_TRACKING=ignore_errors
mkdir -p "$OUTDIR"

mapfile -t INSTANCE_LIST < <(python - "$DATASET" "$SPLIT" "$N" "$IDS" <<'PY'
import sys
from datasets import load_dataset
dataset, split, n, ids = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].strip()
all_ids = sorted(r["instance_id"] for r in load_dataset(dataset, split=split))
sel = [i for i in ids.split() if i in set(all_ids)] if ids else all_ids[:n]
print("\n".join(sel))
PY
)
echo "==> ${#INSTANCE_LIST[@]} instances, config $CONFIG"
[ "${#INSTANCE_LIST[@]}" -gt 0 ] || { echo "no instances resolved"; exit 1; }
FILTER="^($(IFS='|'; echo "${INSTANCE_LIST[*]}"))\$"

python -m minisweagent.run.benchmarks.swebench \
  --subset "$SUBSET" --split "$SPLIT" --filter "$FILTER" \
  -c "$CONFIG" \
  -c "agent.step_limit=${STEP_LIMIT}" -c "agent.cost_limit=${COST_LIMIT}" \
  -c "environment.executable=${CONTAINER_EXE}" \
  -c 'environment.run_args=["--rm", "--network", "none"]' \
  -c "model.model_kwargs.api_base=${OPENAI_COMPATIBLE_BASE_URL:?set OPENAI_COMPATIBLE_BASE_URL}" \
  -c "model.model_kwargs.api_key=${OPENAI_COMPATIBLE_API_KEY:?set OPENAI_COMPATIBLE_API_KEY}" \
  -c "model.model_kwargs.custom_llm_provider=openai" \
  ${MSWEA_MODEL_NAME:+-c "model.model_name=$MSWEA_MODEL_NAME"} \
  --environment-class docker \
  -w "$WORKERS" -o "$OUTDIR"
echo "==> predictions: $OUTDIR/preds.json"
