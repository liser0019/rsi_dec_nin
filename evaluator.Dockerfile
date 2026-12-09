FROM docker.io/library/buildpack-deps@sha256:ae04d58a8e5517c86dc034f07f732dfb142e8952e1299be1075cff05a2683e37

ADD python.tar /home/huawei/miniconda3/envs/torchtitan/
ADD torchtitan.tar /opt/torchtitan/
COPY check_resume.py /opt/pretrain/check_resume.py
ENV PATH=/home/huawei/miniconda3/envs/torchtitan/bin:$PATH \
    PYTHONPATH=/opt/torchtitan PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/tmp HF_HOME=/tmp/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    NGPU=1 MODULE=llama3 CONFIG=llama3_debugmodel_ce_loss
WORKDIR /opt/torchtitan
USER 1000:1000
RUN python -c "import torch, torchtitan.train; print(torch.__version__)"
CMD ["python", "/opt/pretrain/check_resume.py"]
