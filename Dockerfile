FROM docker.hobot.cc/dlp/base:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_INDEX_URL=https://pypi.hobot.cc/simple
ENV PIP_EXTRA_INDEX_URL=https://pypi.hobot.cc/hobot-local/simple
ENV PIP_TRUSTED_HOST=pypi.hobot.cc
ENV PYTHONUNBUFFERED=1

ARG FLASH_ATTN_WHL=flash_attn-2.8.3+cu128torch2.8-cp310-cp310-linux_x86_64.whl

WORKDIR /workspace

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libavcodec-dev \
      libavformat-dev && \
    rm -rf /var/lib/apt/lists/*

RUN pip install -U pip setuptools wheel && \
    pip install --no-build-isolation \
      accelerate==1.12.0 \
      av==16.0.1 \
      boto3==1.35.99 \
      datasets==3.6.0 \
      deepspeed==0.18.5 \
      einops==0.8.1 \
      gitpython==3.1.45 \
      huggingface-hub==0.29.2 \
      hydra-core==1.3.2 \
      imageio==2.37.0 \
      imageio-ffmpeg==0.6.0 \
      jsonlines==4.0.0 \
      modelscope==1.34.0 \
      numpy==1.26.4 \
      omegaconf==2.3.0 \
      packaging==25.0 \
      pandas==2.2.3 \
      pillow==12.0.0 \
      pyarrow==23.0.0 \
      regex==2025.11.3 \
      rich==14.2.0 \
      safetensors==0.5.3 \
      termcolor==2.5.0 \
      tensorboard==2.18.0 \
      tqdm==4.66.5 \
      transformers==4.49.0 \
      typing-extensions==4.15.0 \
      wandb==0.23.1 && \
    pip install --no-build-isolation xformers==0.0.32.post2 && \
    pip install --no-build-isolation torch==2.8.0+cu128 torchvision==0.23.0+cu128 && \
    pip install --no-build-isolation torchcodec==0.7 nvidia-npp-cu12

COPY ${FLASH_ATTN_WHL} /tmp/${FLASH_ATTN_WHL}

RUN pip install --no-build-isolation /tmp/${FLASH_ATTN_WHL} && rm -f /tmp/${FLASH_ATTN_WHL}

RUN python - <<'PY'
import os
import sysconfig
from pathlib import Path

purelib = Path(sysconfig.get_paths()["purelib"])
target = Path("/usr/local/lib/fastwam-nvidia")
target.mkdir(parents=True, exist_ok=True)
for lib_dir in sorted(p for p in purelib.glob("nvidia/*/lib") if p.is_dir()):
    for lib in lib_dir.glob("*.so*"):
        link = target / lib.name
        if not link.exists():
            os.symlink(lib, link)
PY

RUN echo "/usr/local/lib/fastwam-nvidia" > /etc/ld.so.conf.d/fastwam-nvidia.conf && ldconfig

CMD ["/bin/bash"]
