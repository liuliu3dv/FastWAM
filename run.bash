#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="${SCRIPT_DIR}"
WORKDIR="${WORKING_PATH:-$REPO_ROOT}"

FASTWAM_ASSET_ROOT="${FASTWAM_ASSET_ROOT:-/horizon-bucket/robot_lab2/users/tianwei.lin/data/fastwam}"
FASTWAM_VENV="${FASTWAM_VENV:-}"
TASK="${TASK:-libero_uncond_2cam224_1e-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

extract_override_value() {
  local key="$1"
  local raw_args="$2"
  local token
  for token in ${raw_args}; do
    if [[ "${token}" == "${key}="* ]]; then
      echo "${token#${key}=}"
      return 0
    fi
  done
  return 1
}

resolve_model_config_path() {
  local model_name="$1"
  if [[ -z "${model_name}" ]]; then
    return 1
  fi
  if [[ -f "${model_name}" ]]; then
    echo "${model_name}"
    return 0
  fi
  if [[ -f "${WORKDIR}/configs/model/${model_name}.yaml" ]]; then
    echo "${WORKDIR}/configs/model/${model_name}.yaml"
    return 0
  fi
  if [[ -f "${WORKDIR}/configs/model/${model_name}" ]]; then
    echo "${WORKDIR}/configs/model/${model_name}"
    return 0
  fi
  return 1
}

cd "${WORKDIR}"

export PYTHONNOUSERSITE=1
export PYTHONPATH="${WORKDIR}/src:${PYTHONPATH:-}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${FASTWAM_ASSET_ROOT}/model}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"


MODEL_NAME="$(extract_override_value "model" "${EXTRA_ARGS}" || true)"
MODEL_CONFIG_PATH="$(resolve_model_config_path "${MODEL_NAME}" || true)"
MODEL_USES_RAE=0
if [[ -n "${MODEL_CONFIG_PATH}" ]] && grep -Eq '^[[:space:]]*autoencoder_type:[[:space:]]*rae([[:space:]]|$)' "${MODEL_CONFIG_PATH}"; then
  MODEL_USES_RAE=1
fi

echo "[fastwam-main-train] model_config_path=${MODEL_CONFIG_PATH}"
echo "[fastwam-main-train] workdir=${WORKDIR}"
echo "[fastwam-main-train] task=${TASK}"
echo "[fastwam-main-train] nproc_per_node=${NPROC_PER_NODE}"
echo "[fastwam-main-train] nnodes=${NNODES:-1} node_rank=${NODE_RANK:-0}"
echo "[fastwam-main-train] model_root=${DIFFSYNTH_MODEL_BASE_PATH}"
if [[ -n "${MODEL_NAME}" ]]; then
  echo "[fastwam-main-train] model=${MODEL_NAME}"
fi
if [[ -n "${FASTWAM_RAE_REPO:-}" ]]; then
  echo "[fastwam-main-train] rae_repo=${FASTWAM_RAE_REPO}"
fi
if [[ -n "${FASTWAM_RAE_MODEL_ROOT:-}" ]]; then
  echo "[fastwam-main-train] rae_model_root=${FASTWAM_RAE_MODEL_ROOT}"
fi
export HYDRA_FULL_ERROR=1
bash scripts/train_zero1.sh "${NPROC_PER_NODE}" "task=${TASK}" ${EXTRA_ARGS}
