#!/usr/bin/env bash
# One 4B or 8B campaign on the a5411 pool. Use the container's preinstalled Python.
set -eo pipefail
cd "$(dirname "$0")/.."
umask 077
minutes=${RSI_LEASE_MINUTES:-30}
if ! [[ $minutes =~ ^([1-9]|[12][0-9]|30)$ ]]; then
    echo "RSI_LEASE_MINUTES must be between 1 and 30 on a5411" >&2
    exit 2
fi
exec npu-run submit 2 --minutes "$minutes" -- bash -c \
    'source ascend/a5411.sh && exec python3 -u -m ascend.perf "$@" --model "${RSI_MODEL:-4b}" <&3 3<&-' runner "$@" 3<&0
