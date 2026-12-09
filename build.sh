#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
workspace=$(dirname "$here")
evo="$workspace/OpenRSI"
titan="$workspace/learn_torchtitan/torchtitan"
conda_root="${CONDA_ROOT:-$HOME/miniconda3}"
context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT

# Limit the context to selected environment files and committed source. Never
# send the workspace, a user's home directory, or model credentials to Docker.
runtime_archive() {
    local source=$1 target=$2
    shift 2
    tar -cf "$context/$target" --owner=0 --group=0 \
        --exclude='__pycache__' --exclude='*.pyc' --exclude='.git' \
        --exclude='.env' --exclude='direct_url.json' -C "$source" "$@"
}

targets=("$@")
if (( ${#targets[@]} == 0 )); then targets=(agent evaluator); fi
titan_commit=$(git -C "$titan" rev-parse HEAD)
for target in "${targets[@]}"; do
    case "$target" in
        agent|evaluator) ;;
        *) echo "Usage: $0 [agent|evaluator ...]" >&2; exit 2 ;;
    esac
    build_dir="$context/$target"
    mkdir "$build_dir"
    git -C "$titan" archive --format=tar "$titan_commit" \
        LICENSE assets/version.txt pyproject.toml README.md requirements.txt run_train.sh \
        torchtitan tests/assets/tokenizer tests/assets/c4_test > "$build_dir/torchtitan.tar"
    args=(--label "pretrain.torchtitan.revision=$titan_commit")
    case "$target" in
        agent)
            evo_commit=$(git -C "$evo" rev-parse HEAD)
            args+=(--label "pretrain.openrsi.revision=$evo_commit")
            git -C "$evo" archive --format=tar "$evo_commit" \
                LICENSE NOTICE OpenMLE-Evo > "$build_dir/openrsi.tar"
            runtime_archive "$conda_root/envs/py12_base" "$target/python.tar" bin include lib share ssl
            runtime_archive "$evo/OpenMLE-Evo/.venv" "$target/venv.tar" bin lib pyvenv.cfg share
            cp "$here/agent.py" "$build_dir/"
            ;;
        evaluator)
            runtime_archive "$conda_root/envs/torchtitan" "$target/python.tar" \
                bin include lib share ssl compiler_compat aarch64-conda-linux-gnu
            cp "$here/check_resume.py" "$build_dir/"
            ;;
    esac
    cp "$here/$target.Dockerfile" "$build_dir/Dockerfile"
    docker build --network=none --platform linux/arm64 "${args[@]}" \
        -t "pretrain-infra/$target:local" "$build_dir"
done
