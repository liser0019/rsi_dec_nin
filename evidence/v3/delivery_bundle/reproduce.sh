#!/usr/bin/env bash
set -euo pipefail
# Reproducible verification for exported Ascend RSI v3 optimization plugin
# Requires an active 2-card NPU lease (e.g. `npu-run submit 2 --minutes 15 -- bash reproduce.sh`)
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
cd "$REPO_ROOT"
export RSI_DENSE_ONLY=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc-per-node=2 -m rsi_v3.harness \
  --code "$(dirname "$0")/ascend_rsi_plugin.py" \
  --out /tmp/rsi_v3_repro_eval \
  --initial runs/evo-init/8123.pt \
  --seed 8123 --batch 2 --grad-accum 1 --seq 2048 \
  --windows 2 --steps 11 --warmup 3 --dataset corpus
