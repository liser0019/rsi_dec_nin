#!/usr/bin/env bash
# Run inside the existing training container. Never select physical devices manually.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
module=ascend.campaign
minutes=20
if [[ "${1:-}" == "pair" ]]; then
    shift
    module=ascend.pair
elif [[ "${1:-}" == "perf" ]]; then
    shift
    module=ascend.perf
    minutes=28
fi
# Preserve stdin over npu-run job control. The trainer subprocess gets /dev/null.
exec npu-run submit 2 --minutes "$minutes" -- bash -c \
    'source ascend/env.sh && exec python3 -u -m "$@" <&3 3<&-' runner "$module" "$@" 3<&0
