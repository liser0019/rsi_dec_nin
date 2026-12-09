FROM docker.io/library/buildpack-deps@sha256:ae04d58a8e5517c86dc034f07f732dfb142e8952e1299be1075cff05a2683e37

# Preserve prefixes used in venv symlinks, editable package metadata and shebangs.
ADD python.tar /home/huawei/miniconda3/envs/py12_base/
ADD venv.tar /home/huawei/workspace/OpenRSI/OpenMLE-Evo/.venv/
ADD openrsi.tar /home/huawei/workspace/OpenRSI/
ADD torchtitan.tar /opt/torchtitan/
COPY agent.py /opt/pretrain/agent.py
ENV PATH=/home/huawei/workspace/OpenRSI/OpenMLE-Evo/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    LOGGING_DIR=/tmp/evo/logs SUPERIMAGE_DIR=/tmp/evo MLE_BENCH_DATA_DIR=/tmp/evo \
    DEFAULT_SLURM_PARTITION=local DEFAULT_SLURM_ACCOUNT=local DEFAULT_SLURM_QOS=local \
    LITELLM_LOCAL_MODEL_COST_MAP=True AIRA_LITELLM_TIMEOUT=45 AIRA_LITELLM_NUM_RETRIES=0
WORKDIR /home/huawei/workspace/OpenRSI/OpenMLE-Evo
USER 1000:1000
RUN python -c "from dojo.solvers.evo.evo import Evolutionary; from dojo.core.solvers.llm_helpers.backends.lite_llm import LiteLLMClient"
ENTRYPOINT ["python", "/opt/pretrain/agent.py"]
CMD ["--check-api"]
