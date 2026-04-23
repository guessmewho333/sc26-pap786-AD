#!/usr/bin/env bash

set -euo pipefail

\rm -rf core.*

export VCPKG_DISABLE_METRICS=1
export PYTHON_INCLUDE_PATH="$(python3 -c 'from sysconfig import get_paths; print(get_paths()["include"])')"
export PYTHON_LIB_PATH="$(python3 -c 'from sysconfig import get_paths; print(get_paths()["include"])')"
export PYTORCH_NPU_INSTALL_PATH=/usr/local/libtorch_npu/
export PYTORCH_INSTALL_PATH="$(python3 -c 'import torch, os; print(os.path.dirname(os.path.abspath(torch.__file__)))')"
export LIBTORCH_ROOT="${PYTORCH_INSTALL_PATH}"
export LD_LIBRARY_PATH="/usr/local/libtorch_npu/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

XLLM_ROOT="${XLLM_ROOT:-/export/home/limenxin1/xllm}"
XLLM_BIN="${XLLM_BIN:-${XLLM_ROOT}/build/xllm/core/server/xllm}"
XLLM_LOCAL_VENDOR_ROOT="${XLLM_ROOT}/third_party/xllm_ops/build/packages/vendors/xllm"
if [[ -d "${XLLM_LOCAL_VENDOR_ROOT}" ]]; then
  export ASCEND_CUSTOM_OPP_PATH="${XLLM_LOCAL_VENDOR_ROOT}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
  export LD_LIBRARY_PATH="${XLLM_LOCAL_VENDOR_ROOT}/op_api/lib:${XLLM_LOCAL_VENDOR_ROOT}/op_proto/lib/linux/aarch64:${XLLM_LOCAL_VENDOR_ROOT}/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

export ASDOPS_LOG_LEVEL="${ASDOPS_LOG_LEVEL:-ERROR}"
export ASDOPS_LOG_TO_FILE="${ASDOPS_LOG_TO_FILE:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export NPU_MEMORY_FRACTION="${NPU_MEMORY_FRACTION:-0.98}"
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE="${ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE:-3}"
export ATB_WORKSPACE_MEM_ALLOC_GLOBAL="${ATB_WORKSPACE_MEM_ALLOC_GLOBAL:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
if [[ -z "${HCCL_IF_BASE_PORT:-}" ]]; then
  export HCCL_IF_BASE_PORT="$((RANDOM % (60000 - 40000 + 1) + 40000))"
fi

MODEL_PATH="${MODEL_PATH:-/export/home/models/Qwen3-0.6B}"
MASTER_NODE_ADDR="${MASTER_NODE_ADDR:-127.0.0.1:5617}"
START_PORT="${START_PORT:-18990}"
START_DEVICE="${START_DEVICE:-0}"
SCENARIO="${SCENARIO:-rec}"
NNODES="${NNODES:-1}"
BEAM_WIDTH="${BEAM_WIDTH:-128}"
MAX_DECODE_ROUNDS="${MAX_DECODE_ROUNDS:-3}"
REC_WORKER_MAX_CONCURRENCY="${REC_WORKER_MAX_CONCURRENCY:-1}"
COMMUNICATION_BACKEND="${COMMUNICATION_BACKEND:-hccl}"
ENABLE_GRAPH="${ENABLE_GRAPH:-false}"
ENABLE_GRAPH_MODE_DECODE_NO_PADDING="${ENABLE_GRAPH_MODE_DECODE_NO_PADDING:-false}"
ENABLE_REC_FAST_SAMPLER="${ENABLE_REC_FAST_SAMPLER:-true}"
ENABLE_TOPK_SORTED="${ENABLE_TOPK_SORTED:-false}"
RUN_IN_BACKGROUND="${RUN_IN_BACKGROUND:-1}"
LOG_TO_STDOUT="${LOG_TO_STDOUT:-0}"
MODEL_NAME="$(basename "${MODEL_PATH}")"

case "${SCENARIO}" in
  llm)
    DEFAULT_MAX_TOKENS_PER_BATCH=20000
    DEFAULT_MAX_SEQS_PER_BATCH=3000
    DEFAULT_MAX_MEMORY_UTILIZATION=0.5
    DEFAULT_MAX_CACHE_SIZE=0
    ;;
  rec)
    DEFAULT_MAX_TOKENS_PER_BATCH=8192
    DEFAULT_MAX_SEQS_PER_BATCH=4
    DEFAULT_MAX_MEMORY_UTILIZATION=0.8
    DEFAULT_MAX_CACHE_SIZE=500000
    ;;
  *)
    echo "Unknown SCENARIO=${SCENARIO}, expected llm or rec" >&2
    exit 1
    ;;
esac

MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-${DEFAULT_MAX_MEMORY_UTILIZATION}}"
MAX_TOKENS_PER_BATCH="${MAX_TOKENS_PER_BATCH:-${DEFAULT_MAX_TOKENS_PER_BATCH}}"
MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-${DEFAULT_MAX_SEQS_PER_BATCH}}"
MAX_CACHE_SIZE="${MAX_CACHE_SIZE:-${DEFAULT_MAX_CACHE_SIZE}}"
LOG_DIR="${LOG_DIR:-log_${SCENARIO}_${MODEL_NAME}_beam_${BEAM_WIDTH}_npu}"
PID_FILE="${PID_FILE:-${LOG_DIR}/xllm.pid}"

if [[ ! -x "${XLLM_BIN}" ]]; then
  echo "xllm binary not found or not executable: ${XLLM_BIN}" >&2
  exit 1
fi

echo "Using xllm binary: ${XLLM_BIN}"
mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

for ((i = 0; i < NNODES; i++)); do
  PORT=$((START_PORT + i))
  DEVICE=$((START_DEVICE + i))
  LOG_FILE="${LOG_DIR}/node_${i}.log"

  SERVER_ARGS=(
    --model "${MODEL_PATH}"
    --port "${PORT}"
    --devices="npu:${DEVICE}"
    --master_node_addr="${MASTER_NODE_ADDR}"
    --nnodes="${NNODES}"
    --node_rank="${i}"
    --communication_backend="${COMMUNICATION_BACKEND}"
    --max_memory_utilization="${MAX_MEMORY_UTILIZATION}"
    --max_tokens_per_batch="${MAX_TOKENS_PER_BATCH}"
    --max_seqs_per_batch="${MAX_SEQS_PER_BATCH}"
    --max_cache_size="${MAX_CACHE_SIZE}"
    --block_size=1
    --enable_prefix_cache=false
    --enable_chunked_prefill=false
    --enable_schedule_overlap=false
  )

  if [[ "${SCENARIO}" == "rec" ]]; then
    SERVER_ARGS+=(
      --backend=rec
      --beam_width="${BEAM_WIDTH}"
      --max_decode_rounds="${MAX_DECODE_ROUNDS}"
      --rec_worker_max_concurrency="${REC_WORKER_MAX_CONCURRENCY}"
      --enable_graph="${ENABLE_GRAPH}"
      --enable_graph_mode_decode_no_padding="${ENABLE_GRAPH_MODE_DECODE_NO_PADDING}"
      --enable_rec_fast_sampler="${ENABLE_REC_FAST_SAMPLER}"
      --enable_topk_sorted="${ENABLE_TOPK_SORTED}"
    )
  else
    SERVER_ARGS+=(--backend=llm)
  fi

  echo "Starting scenario=${SCENARIO} model=${MODEL_PATH} beam_width=${BEAM_WIDTH} device=npu:${DEVICE} port=${PORT} log=${LOG_FILE}"

  if [[ "${LOG_TO_STDOUT}" == "1" ]]; then
    if [[ "${RUN_IN_BACKGROUND}" == "1" ]]; then
      "${XLLM_BIN}" "${SERVER_ARGS[@]}" &
      echo $! >> "${PID_FILE}"
    else
      "${XLLM_BIN}" "${SERVER_ARGS[@]}"
    fi
  else
    if [[ "${RUN_IN_BACKGROUND}" == "1" ]]; then
      "${XLLM_BIN}" "${SERVER_ARGS[@]}" > "${LOG_FILE}" 2>&1 &
      echo $! >> "${PID_FILE}"
    else
      "${XLLM_BIN}" "${SERVER_ARGS[@]}" > "${LOG_FILE}" 2>&1
    fi
  fi
done

echo "Started ${NNODES} xllm process(es); pid file: ${PID_FILE}"
