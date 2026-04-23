#!/usr/bin/env bash

set -euo pipefail

\rm -rf core.*

export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export VCPKG_DISABLE_METRICS=1
# export CUDA_VISIBLE_DEVICES="1"
# export CUDA_LAUNCH_BLOCKING=1
# export FLASHINFER_OPS_PATH=/export/home/zhangxu709/aot-ops
# export FLASHINFER_OPS_PATH=/export/home/wangyifan/open_softwares_1219/flashinfer/aot-ops
# used by lmx 2026 0319
# export FLASHINFER_OPS_PATH=/export/home/limenxin1/xllm_wyf/cached_ops
export FLASHINFER_OPS_PATH=/export/home/limenxin1/cached_ops
# export FLASHINFER_OPS_PATH=/export/home/limenxin1/flashinfer/aot-ops

# MODEL_PATH="/export/home/dengyingxu1/models/Qwen3-32B-W8A8"
# MODEL_PATH="/export/home/dengyingxu1/models/Qwen3-8B"
# MODEL_PATH="/export/home/dengyingxu1/models/Qwen3-14B"
# MODEL_PATH="/export/home/limenxin1/models/Qwen3-8B"
# MODEL_PATH="/export/home/liuliangyu.9/models/Qwen3-0.6B"
MODEL_PATH="${MODEL_PATH:-/export/home/limenxin1/models/Qwen3-0.6B}"
# MODEL_PATH="/export/home/models/mbox_qwen_3b_7_raw"
# MODEL_PATH="/export/home/zhangminchao1/models/Qwen3-4B"
# MODEL_PATH="/export/home/limenxin1/models/models/DeepSeek-R1-sub"

MASTER_NODE_ADDR="${MASTER_NODE_ADDR:-127.0.0.1:38734}"
START_PORT="${START_PORT:-18990}"
START_DEVICE="${START_DEVICE:-5}"
SCENARIO="${SCENARIO:-llm}"
BEAM_WIDTH="${BEAM_WIDTH:-128}"
MAX_DECODE_ROUNDS="${MAX_DECODE_ROUNDS:-3}"
REC_WORKER_MAX_CONCURRENCY="${REC_WORKER_MAX_CONCURRENCY:-1}"
NNODES="${NNODES:-1}"
MODEL_NAME="$(basename "${MODEL_PATH}")"

case "${SCENARIO}" in
  llm)
    DEFAULT_MAX_TOKENS_PER_BATCH=20000
    DEFAULT_MAX_SEQS_PER_BATCH=3000
    ;;
  rec)
    DEFAULT_MAX_TOKENS_PER_BATCH=4096
    DEFAULT_MAX_SEQS_PER_BATCH=4
    ;;
  *)
    echo "Unknown SCENARIO=${SCENARIO}, expected llm or rec"
    exit 1
    ;;
esac

MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.5}"
MAX_TOKENS_PER_BATCH="${MAX_TOKENS_PER_BATCH:-${DEFAULT_MAX_TOKENS_PER_BATCH}}"
MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-${DEFAULT_MAX_SEQS_PER_BATCH}}"
LOG_DIR="${LOG_DIR:-log_${SCENARIO}_${MODEL_NAME}_beam_${BEAM_WIDTH}}"
PID_FILE="${PID_FILE:-${LOG_DIR}/xllm.pid}"

# export GLOG_minloglevel=2
# export GLOG_v=0
export HCCL_IF_BASE_PORT=25598
# export GLOG_v=100
# export GLOG_v=10
# export CUDA_LAUNCH_BLOCKING=1

# /export/home/limenxin1/xllm_lmx/xllm/build/xllm/core/server/xllm 
# /export/home/limenxin1/xllm_lmx/step_by_step/xllm/build/xllm/core/server/xllm

# CUDA_VISIBLE_DEVICES="1" /opt/nvidia/nsight-systems/2024.6.1/bin/nsys profile --cuda-graph-trace=node --stats=true --gpu-metrics-devices=1 --trace=cuda,cudnn,cublas,cublas-verbose,osrt,nvtx --delay=40 --duration=3 bin/9n_predictor_server --flagfile=conf/9n_predictor_server.gflags
# XLLM_BIN_NEW="/export/home/limenxin1/xllm_wyf/xllm/build/lib.linux-x86_64-cpython-312/xllm/xllm"
XLLM_BIN_OLD="/export/home/limenxin1/xllm/build/xllm/core/server/xllm"
# if [[ -x "$XLLM_BIN_NEW" ]]; then
#   XLLM_BIN="$XLLM_BIN_NEW"
# else
XLLM_BIN="$XLLM_BIN_OLD"
# fi

# XLLM_BIN="/export/home/limenxin1/xllm_wyf/xllm/build/xllm/core/server/xllm"
echo "Using xllm binary: $XLLM_BIN"
mkdir -p "$LOG_DIR"
: > "$PID_FILE"
# for (( i=0; i<$NNODES; i++ ))
# do
#   PORT=$((START_PORT + i))
#   DEVICE=$((START_DEVICE + i))
#   LOG_FILE="$LOG_DIR/node_$i.log"
#   # /opt/nvidia/nsight-systems/2024.6.1/bin/nsys profile --cuda-graph-trace=node --stats=true --gpu-metrics-devices=1 --trace=cuda,cudnn,cublas,cublas-verbose,osrt,nvtx --delay=20 --duration=4 \
#   "$XLLM_BIN" \
#     --model $MODEL_PATH \
#     --devices="cuda:$DEVICE" \
#     --port $PORT \
#     --master_node_addr=$MASTER_NODE_ADDR \
#     --nnodes=$NNODES \
#     --block_size=1 \
#     --max_memory_utilization=0.3 \
#     --enable_prefix_cache=false \
#     --enable_chunked_prefill=false \
#     --enable_schedule_overlap=false \
#     --node_rank=$i \
#     --backend=rec \
#     --max_decode_rounds=5 \
#     --max_seqs_per_batch=4 \
#     --beam_width=128 \
#     --max_tokens_per_batch=4096 \
#     --enable_graph=true \
#     --enable_prefill_piecewise_graph=true \
#     --enable_graph_mode_decode_no_padding=true \
#     --rec_worker_max_concurrency=2 \
#     --enable_rec_fast_sampler=true \
#     --enable_topk_sorted=false \
#     > $LOG_FILE 2>&1 &
# done
  #  
  
  #   --enable_xattention_one_stage=false \
#  
# for (( i=0; i<$NNODES; i++ ))
# do
#   PORT=$((START_PORT + i))
#   DEVICE=$((START_DEVICE + i))
#   LOG_FILE="$LOG_DIR/node_$i.log"
#   # /opt/nvidia/nsight-systems/2024.6.1/bin/nsys profile --cuda-graph-trace=node --stats=true --gpu-metrics-devices=1 --trace=cuda,cudnn,cublas,cublas-verbose,osrt,nvtx --delay=20 --duration=4 \
#   /export/home/limenxin1/xllm_wyf/xattention_back/build/xllm/core/server/xllm \
#     --model $MODEL_PATH \
#     --devices="cuda:$DEVICE" \
#     --port $PORT \
#     --master_node_addr=$MASTER_NODE_ADDR \
#     --nnodes=$NNODES \
#     --node_rank=$i \
#     --block_size=1 \
#     --max_tokens_per_batch=8192 \
#     --max_seqs_per_batch=4 \
#     --max_memory_utilization=0.8 \
#     --max_cache_size=500000 \
#     --max_decode_rounds=5 \
#     --beam_width=128 \
#     --max_token_per_req=1000 \
#     --backend=rec \
#     --enable_graph=false \
#     --enable_graph_mode_decode_no_padding=false \
#     --enable_prefill_piecewise_graph=false \
#     --enable_qwen3_fused_qk_norm_rope_kernel=false \
#     --enable_xattention_two_stage_decode=true \
#     --enable_fast_sampler=false \
#     > $LOG_FILE 2>&1 &
# done
# --enable_graph=false \
# --rec_worker_max_concurrency=1 \
# --enable_xattention_two_stage_decode=true \

#  --enable_graph=false \

# --enable_xattention_two_stage_decode=fasle \

# --enable_graph=true \
    # --v=0 \
    # --force_graph_eager=false \
# --backend=rec \
# --enable_xattention_two_stage_decode=true \



# taskset -c 0-23,96-119 \
# main分支的启动代码
for (( i=0; i<$NNODES; i++ ))
do
  PORT=$((START_PORT + i))
  DEVICE=$((START_DEVICE + i))
  LOG_FILE="$LOG_DIR/node_$i.log"
  echo "Starting scenario=${SCENARIO} model=${MODEL_PATH} beam_width=${BEAM_WIDTH} device=${DEVICE} port=${PORT} log=${LOG_FILE}"

  SERVER_ARGS=(
    --model "$MODEL_PATH"
    --port "$PORT"
    --devices="cuda:$DEVICE"
    --master_node_addr="$MASTER_NODE_ADDR"
    --nnodes="$NNODES"
    --node_rank="$i"
    --max_memory_utilization="$MAX_MEMORY_UTILIZATION"
    --max_tokens_per_batch="$MAX_TOKENS_PER_BATCH"
    --max_seqs_per_batch="$MAX_SEQS_PER_BATCH"
    --block_size=1
    --enable_prefix_cache=false
    --enable_chunked_prefill=false
    --enable_schedule_overlap=false
  )

  if [[ "${SCENARIO}" == "rec" ]]; then
    SERVER_ARGS+=(
      --backend=rec
      --max_decode_rounds="$MAX_DECODE_ROUNDS"
      --beam_width="$BEAM_WIDTH"
      --enable_graph=true
      --enable_prefill_piecewise_graph=true
      --enable_graph_mode_decode_no_padding=true
      --rec_worker_max_concurrency="$REC_WORKER_MAX_CONCURRENCY"
      --enable_rec_fast_sampler=true
      --enable_topk_sorted=false
    )
  fi

  # /opt/nvidia/nsight-systems/2024.6.1/bin/nsys profile --cuda-graph-trace=node --stats=true --gpu-metrics-devices=1 --trace=cuda,cudnn,cublas,cublas-verbose,osrt,nvtx --delay=40 --duration=3 \
  "$XLLM_BIN" "${SERVER_ARGS[@]}" > "$LOG_FILE" 2>&1 &

  echo $! >> "$PID_FILE"
done

echo "Started ${NNODES} xllm process(es); pid file: ${PID_FILE}"

# for (( i=0; i<$NNODES; i++ ))
# do
#   PORT=$((START_PORT + i))
#   DEVICE=$((START_DEVICE + i))
#   LOG_FILE="$LOG_DIR/node_$i.log"
#   /export/home/wangyifan/Code/xllm/build/xllm/core/server/xllm \
#     --model $MODEL_PATH \
#     --port $PORT \
#     --devices="cuda:$DEVICE" \
#     --master_node_addr=$MASTER_NODE_ADDR \
#     --nnodes=$NNODES \
#     --node_rank=$i \
    # --max_memory_utilization=0.8 \
    # --max_tokens_per_batch=20000 \
    # --max_seqs_per_batch=32 \
    # --block_size=128 \
    # --backend=vlm \
    # --enable_shm=true \
    # --enable_prefix_cache=false \
    # --enable_chunked_prefill=false \
    # --enable_schedule_overlap=false \
    # --max_concurrent_requests=64 \
    # --model_id=Qwen2.5-VL-72B-Instruct \
    # --limit_image_per_prompt 4
#     > $LOG_FILE 2>&1 &
# done
