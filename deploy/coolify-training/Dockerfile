FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app \
    TORCH_HOME=/opt/torch OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates util-linux \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.10.0+cu128 torchvision==0.25.0+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir numpy==2.3.1 h5py==3.15.1 einops==0.8.1
RUN git init /opt/dinov2 \
    && git -C /opt/dinov2 remote add origin https://github.com/facebookresearch/dinov2.git \
    && git -C /opt/dinov2 fetch --depth 1 origin 7764ea0f912e53c92e82eb78a2a1631e92725fc8 \
    && git -C /opt/dinov2 checkout --detach FETCH_HEAD \
    && git init /opt/jepa-wms \
    && git -C /opt/jepa-wms remote add origin https://github.com/facebookresearch/jepa-wms.git \
    && git -C /opt/jepa-wms fetch --depth 1 origin 13cf1d9c7e476f53c17714d2e0f1dc239a883ce0 \
    && git -C /opt/jepa-wms checkout --detach FETCH_HEAD
RUN mkdir -p /opt/torch/hub/checkpoints \
    && curl -fL --retry 3 https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth \
        -o /opt/torch/hub/checkpoints/dinov2_vits14_pretrain.pth \
    && echo 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9  /opt/torch/hub/checkpoints/dinov2_vits14_pretrain.pth' | sha256sum -c - \
    && python -c 'import torch; torch.hub.load("/opt/dinov2", "dinov2_vits14", source="local", pretrained=True)'
WORKDIR /app
COPY scripts/train_rover_baseline.py scripts/train_rover_jepa.py scripts/train_rover_jepa_scaled.py scripts/rover_training_bundle.py ./scripts/
COPY src/rover_training.py ./src/
COPY deploy/coolify-training/train.py deploy/coolify-training/start.sh ./deploy/coolify-training/
RUN pip freeze > /opt/packages.txt \
    && sha256sum scripts/*.py src/*.py deploy/coolify-training/* /opt/packages.txt > /opt/source.sha256 \
    && python -m scripts.train_rover_jepa_scaled --help
ENTRYPOINT ["/bin/bash", "/app/deploy/coolify-training/start.sh"]
