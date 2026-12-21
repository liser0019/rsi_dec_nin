# Source from the root of rsi_dec_nin. No changes to device visibility.
export PYTHONPATH="${FSDPTURBO_ROOT:-$PWD/../FSDPTurbo}:${PYTHONPATH:-}"
export OPENRSI_ROOT="${OPENRSI_ROOT:-$PWD/../OpenRSI}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 HCCL_DETERMINISTIC=True CLOSE_MATMUL_K_SHIFT=1 PYTHONHASHSEED=7123
export TASK_QUEUE_ENABLE=2 HCCL_OP_EXPANSION_MODE=AI_CPU
export GLOO_SOCKET_IFNAME=lo
export HCCL_ALGO='allgather:mesh;reducescatter:mesh'
