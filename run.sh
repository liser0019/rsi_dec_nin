#!/usr/bin/env bash
# Run a new campaign, or resume the directory passed as the second argument.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == --extend ]]; then
    shift
    exec python3 -u stages.py --from "$@"
fi
rounds=${1:-5}
mkdir -p -m 700 runs
if [[ $# -ge 2 ]]; then
    directory=$2
else
    directory=$(mktemp -d "$PWD/runs/t01-XXXXXXXX")
fi
model_args=()
if [[ -n ${T01_MODEL:-} ]]; then model_args=(--model-size "$T01_MODEL"); fi
if ! python3 - "$directory/campaign.json" "$rounds" "${T01_MODEL:-}" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
state = json.loads(path.read_text()) if path.is_file() else {}
size = state.get("model_size", "0.6B")
sys.exit(0 if state.get("phase") == "已完成" and state.get("rounds") == int(sys.argv[2]) and sys.argv[3] in ("", size) else 1)
PY
then
    python3 -u evolve.py --rounds "$rounds" --resume "$directory" "${model_args[@]}"
fi
python3 -u verify.py "$directory"
python3 export_report.py "$directory/campaign.json"
