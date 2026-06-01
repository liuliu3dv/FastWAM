#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="${SCRIPT_DIR}"
WORKDIR="${WORKING_PATH:-$REPO_ROOT}"

FASTWAM_ASSET_ROOT="${FASTWAM_ASSET_ROOT:-/horizon-bucket/robot_lab2/users/tianwei.lin/data/fastwam}"
PYTHON="${PYTHON:-python3}"
TASK="${TASK:-libero_uncond_2cam224_1e-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
FASTWAM_ACCELERATE_CONFIG="${FASTWAM_ACCELERATE_CONFIG:-scripts/accelerate_configs/accelerate_zero2_ds.yaml}"
EXTRA_ARGS="${EXTRA_ARGS:-model=fastwam_lance data.train.keep_context_padding=false batch_size=8 gradient_accumulation_steps=1 max_steps=43400 num_workers=4 model.lance_loader.use_gradient_checkpointing=false}"
FASTWAM_DEBUG_CUDA_SYNC="${FASTWAM_DEBUG_CUDA_SYNC:-0}"
CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"
NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-0}"
TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-${NCCL_ASYNC_ERROR_HANDLING}}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
FASTWAM_TENSORBOARD_ROOT="${FASTWAM_TENSORBOARD_ROOT:-/job_tboard}"

NUM_MACHINES="${NUM_MACHINES:-${NNODES:-1}}"
MACHINE_RANK="${MACHINE_RANK:-${NODE_RANK:-0}}"
MAIN_PROCESS_IP="${MAIN_PROCESS_IP:-${MASTER_ADDR:-127.0.0.1}}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-${MASTER_PORT:-29500}}"

is_integer() {
  [[ "${1}" =~ ^[0-9]+$ ]]
}

parse_rank_file() {
  local rank_file="$1"
  local -a tokens=()
  read -r -a tokens < "${rank_file}"

  local i=0
  while (( i < ${#tokens[@]} )); do
    case "${tokens[i]}" in
      --machine_rank)
        MACHINE_RANK="${tokens[i + 1]:-0}"
        i=$((i + 2))
        ;;
      --main_process_ip)
        MAIN_PROCESS_IP="${tokens[i + 1]:-127.0.0.1}"
        i=$((i + 2))
        ;;
      *)
        i=$((i + 1))
        ;;
    esac
  done
}

sync_run_id() {
  local task_basename="$1"
  RUN_ID_SYNC_TIMEOUT="${RUN_ID_SYNC_TIMEOUT:-180}"
  RUN_ID_SYNC_PORT="${RUN_ID_SYNC_PORT:-$((MAIN_PROCESS_PORT + 11))}"

  export RUN_ID_SYNC_HOST="${MAIN_PROCESS_IP}"
  export RUN_ID_SYNC_PORT
  export RUN_ID_SYNC_TIMEOUT
  export RUN_ID_SYNC_MACHINE_RANK="${MACHINE_RANK}"
  export RUN_ID_SYNC_NUM_MACHINES="${NUM_MACHINES}"
  export RUN_ID_SYNC_TASK_BASENAME="${task_basename}"

  RUN_ID="$(
    "${PYTHON}" - <<'PY'
import datetime
import os
from datetime import timedelta

import torch.distributed as dist

host = os.environ["RUN_ID_SYNC_HOST"]
port = int(os.environ["RUN_ID_SYNC_PORT"])
timeout_s = int(os.environ["RUN_ID_SYNC_TIMEOUT"])
machine_rank = int(os.environ["RUN_ID_SYNC_MACHINE_RANK"])
num_machines = int(os.environ["RUN_ID_SYNC_NUM_MACHINES"])
task_basename = os.environ.get("RUN_ID_SYNC_TASK_BASENAME", "train")

store = dist.TCPStore(
    host_name=host,
    port=port,
    world_size=num_machines,
    is_master=(machine_rank == 0),
    timeout=timedelta(seconds=timeout_s),
)
key = f"run_id::{task_basename}"
if machine_rank == 0:
    run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    store.set(key, run_id)
run_id = store.get(key).decode("utf-8")
print(run_id)
PY
  )"

  echo "[fastwam-lance-train] run_id_sync host=${RUN_ID_SYNC_HOST} port=${RUN_ID_SYNC_PORT} run_id=${RUN_ID}"
}

cd "${WORKDIR}"
bash "${REPO_ROOT}/setup.bash"

if [[ -f "${WORKDIR}/rank" ]]; then
  parse_rank_file "${WORKDIR}/rank"
fi

if [[ -f /job_data/mpi_hosts ]]; then
  NUM_MACHINES="$(wc -l < /job_data/mpi_hosts | tr -d ' ')"
fi

if ! is_integer "${NUM_MACHINES}" || ! is_integer "${MACHINE_RANK}"; then
  echo "Error: NUM_MACHINES (${NUM_MACHINES}) and MACHINE_RANK (${MACHINE_RANK}) must be integers." >&2
  exit 1
fi

export PYTHONPATH="${WORKDIR}/src:${PYTHONPATH:-}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${FASTWAM_ASSET_ROOT}/model}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export FASTWAM_DEBUG_CUDA_SYNC
export CUDA_LAUNCH_BLOCKING
export NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_ASYNC_ERROR_HANDLING
export PYTORCH_CUDA_ALLOC_CONF
export FASTWAM_TENSORBOARD_ROOT

TASK_BASENAME="${TASK%.yaml}"
TASK_BASENAME="${TASK_BASENAME##*/}"

TRAIN_ARGS=("task=${TASK}")
if (( NUM_MACHINES > 1 )); then
  if [[ -z "${RUN_ID:-}" ]]; then
    sync_run_id "${TASK_BASENAME}"
  fi
  TRAIN_ARGS+=(
    "output_dir=/job_data/runs/${TASK_BASENAME}/${RUN_ID}"
    "wandb.name=${TASK_BASENAME}"
  )
fi

# shellcheck disable=SC2206
EXTRA_ARGS_ARR=(${EXTRA_ARGS})

echo "[fastwam-lance-train] workdir=${WORKDIR}"
echo "[fastwam-lance-train] task=${TASK}"
echo "[fastwam-lance-train] nproc_per_node=${NPROC_PER_NODE}"
echo "[fastwam-lance-train] num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK}"
echo "[fastwam-lance-train] main_process_ip=${MAIN_PROCESS_IP} main_process_port=${MAIN_PROCESS_PORT}"
echo "[fastwam-lance-train] accelerate_config=${FASTWAM_ACCELERATE_CONFIG}"
echo "[fastwam-lance-train] extra_args=${EXTRA_ARGS}"
echo "[fastwam-lance-train] model_root=${DIFFSYNTH_MODEL_BASE_PATH}"
echo "[fastwam-lance-train] debug_cuda_sync=${FASTWAM_DEBUG_CUDA_SYNC} cuda_launch_blocking=${CUDA_LAUNCH_BLOCKING} nccl_async_error_handling=${NCCL_ASYNC_ERROR_HANDLING}"
echo "[fastwam-lance-train] torch_nccl_async_error_handling=${TORCH_NCCL_ASYNC_ERROR_HANDLING}"
echo "[fastwam-lance-train] pytorch_cuda_alloc_conf=${PYTORCH_CUDA_ALLOC_CONF}"
echo "[fastwam-lance-train] tensorboard_root=${FASTWAM_TENSORBOARD_ROOT}"

LAUNCH_ARGS=(
  --config_file "${FASTWAM_ACCELERATE_CONFIG}"
)

if (( NUM_MACHINES > 1 )); then
  TOTAL_PROCESSES=$((NUM_MACHINES * NPROC_PER_NODE))
  LAUNCH_ARGS+=(
    --num_machines "${NUM_MACHINES}"
    --num_processes "${TOTAL_PROCESSES}"
    --machine_rank "${MACHINE_RANK}"
    --main_process_ip "${MAIN_PROCESS_IP}"
    --main_process_port "${MAIN_PROCESS_PORT}"
  )
else
  LAUNCH_ARGS+=(--num_processes "${NPROC_PER_NODE}")
fi

"${PYTHON}" -m accelerate.commands.launch \
  "${LAUNCH_ARGS[@]}" \
  scripts/train.py \
  "${TRAIN_ARGS[@]}" \
  "${EXTRA_ARGS_ARR[@]}"
