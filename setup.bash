#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="${SCRIPT_DIR}"
WORKDIR="${WORKING_PATH:-$REPO_ROOT}"

FASTWAM_ASSET_ROOT="${FASTWAM_ASSET_ROOT:-/horizon-bucket/robot_lab2/users/tianwei.lin/data/fastwam}"
FASTWAM_CONDA_ENV="${FASTWAM_CONDA_ENV:-/home/users/nemo.liu/anaconda3/envs/fastwam}"
if [[ -z "${PYTHON:-}" && -x "${FASTWAM_CONDA_ENV}/bin/python" ]]; then
  PYTHON="${FASTWAM_CONDA_ENV}/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi
PYPI_INDEX="${PYPI_INDEX:-https://pypi.hobot.cc/simple}"
PYPI_EXTRA_INDEX="${PYPI_EXTRA_INDEX:-https://pypi.hobot.cc/hobot-local/simple}"
PIP_TIMEOUT="${PIP_TIMEOUT:-300}"
PIP_RETRIES="${PIP_RETRIES:-20}"
if [[ -z "${FASTWAM_TENSORBOARD_ROOT:-}" ]]; then
  if [[ -d /job_tboard || -w / ]]; then
    FASTWAM_TENSORBOARD_ROOT="/job_tboard"
  else
    FASTWAM_TENSORBOARD_ROOT="${WORKDIR}/job_tboard"
  fi
fi
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-/horizon-bucket/robot_lab/users/zexin.yin/upload_files/flash_attn-2.8.3+cu128torch2.8-cp310-cp310-linux_x86_64.whl}"

cd "${WORKDIR}"

pip_install() {
  "${PYTHON}" -m pip install --prefer-binary --no-build-isolation "$@" \
    --timeout "${PIP_TIMEOUT}" \
    --retries "${PIP_RETRIES}" \
    -i "${PYPI_INDEX}" \
    --extra-index-url "${PYPI_EXTRA_INDEX}"
}

python_has_module() {
  "${PYTHON}" - "$1" <<'PY'
import importlib.util
import sys

sys.exit(0 if importlib.util.find_spec(sys.argv[1]) is not None else 1)
PY
}

torch_matches_target() {
  "${PYTHON}" - <<'PY'
import sys

try:
    import torch
except Exception:
    sys.exit(1)

version = getattr(torch, "__version__", "")
cuda_version = getattr(torch.version, "cuda", None)
print(f"[setup] existing torch={version} cuda={cuda_version}")
sys.exit(0 if version == "2.8.0+cu128" and cuda_version == "12.8" else 1)
PY
}

python_module_matches_version() {
  "${PYTHON}" - "$1" "$2" <<'PY'
import importlib
import sys

module_name, target = sys.argv[1], sys.argv[2]

try:
    module = importlib.import_module(module_name)
except Exception:
    sys.exit(1)

version = getattr(module, "__version__", "")
print(f"[setup] existing {module_name}={version}")
sys.exit(0 if version == target else 1)
PY
}

if [[ "${FASTWAM_CLUSTER_SETUP:-0}" == "1" ]]; then
  echo "[setup] installing cluster dependencies"
  "${PYTHON}" --version
  "${PYTHON}" -m ensurepip --upgrade || true
  "${PYTHON}" -m pip install -U pip setuptools wheel \
    --timeout "${PIP_TIMEOUT}" \
    --retries "${PIP_RETRIES}" \
    -i "${PYPI_INDEX}" \
    --extra-index-url "${PYPI_EXTRA_INDEX}"

  if ! torch_matches_target; then
    pip_install torch==2.8.0 torchvision==0.23.0
  fi

  if ! python_module_matches_version xformers 0.0.32.post2; then
    pip_install xformers==0.0.32.post2
  fi

  pip_install torchcodec==0.7 nvidia-npp-cu12 psutil

  if ! python_module_matches_version flash_attn 2.8.3; then
    if [[ ! -f "${FLASH_ATTN_WHEEL}" ]]; then
      echo "[setup] missing flash-attn wheel: ${FLASH_ATTN_WHEEL}" >&2
      exit 1
    fi
    pip_install "${FLASH_ATTN_WHEEL}"
  fi

  pip_install -e .
  export PATH="${PATH}:${HOME}/.local/bin"
fi

mkdir -p "${FASTWAM_TENSORBOARD_ROOT}"
mkdir -p data
ln -sfn "${FASTWAM_ASSET_ROOT}/model" checkpoints
ln -sfn "${FASTWAM_ASSET_ROOT}/data/libero" data/libero_mujoco3.3.2
ln -sfn "${FASTWAM_ASSET_ROOT}/text_embeds_cache" data/text_embeds_cache

echo "[setup] asset_root=${FASTWAM_ASSET_ROOT}"
echo "[setup] tensorboard_root=${FASTWAM_TENSORBOARD_ROOT}"
