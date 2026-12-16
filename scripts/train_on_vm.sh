#!/usr/bin/env bash
# Train on the GPU VM: S3 raw data -> preprocess -> pre-train -> fine-tune
#   -> artifacts in artifacts/<run_id>/ (+ S3 if ARTIFACTS_S3 is set)
#   -> pushed to the GitHub artifacts repo.
#
#   RAW="s3://bucket/path with spaces/batch3_data_10k" ARTIFACTS_S3=s3://my-bucket/pragma/artifacts \
#     bash scripts/train_on_vm.sh [extra --set overrides]
#
# Run it inside tmux so it survives SSH disconnects:   tmux new -s train
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

: "${RAW:?set RAW to the S3 prefix holding events/ profiles/ labels/}"
ARTIFACTS_REPO="${ARTIFACTS_REPO:-https://github.com/ujjwalps/FM-Training-Team3-Wellington.git}"
RUN_ID="${RUN_ID:-pragma-$(date -u +%Y%m%d-%H%M%S)}"

ARGS=(--config configs/gpu.yaml
      --set "data.source=$RAW"
      --set "publish.github_repo=$ARTIFACTS_REPO"
      --run-id "$RUN_ID")
[[ -n "${ARTIFACTS_S3:-}" ]] && ARGS+=(--set "artifacts.s3_uri=$ARTIFACTS_S3")

python -m pragma.pipeline "${ARGS[@]}" "$@" 2>&1 | tee "train-$RUN_ID.log"
