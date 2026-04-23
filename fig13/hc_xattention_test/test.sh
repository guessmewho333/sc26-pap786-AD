#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs_perf}"
mkdir -p "${LOG_DIR}"

BACKEND="${BACKEND:-xllm}"
ENABLE_ACLGRAPH="${ENABLE_ACLGRAPH:-true}"
BEAM_WIDTH="${BEAM_WIDTH:-512}"
DATASET_NAME="${DATASET_NAME:-random}"
NUM_PROMPT="${NUM_PROMPT:-300}"
RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-1}"
REQUEST_RATE="${REQUEST_RATE:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-10}"
FULL_WARMUP_RUNS="${FULL_WARMUP_RUNS:-1}"
DISABLE_STREAM="${DISABLE_STREAM:-true}"
MODE="${MODE:-perf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18990}"
DATASET_PATH="${DATASET_PATH:-${SCRIPT_DIR}/Amazon.json}"
TOKENIZER_PATH="${TOKENIZER_PATH:-/export/home/models/Qwen3-0.6B}"
INPUT_LENGTHS="${INPUT_LENGTHS:-50}"
MODEL_NAME="$(basename "${TOKENIZER_PATH}")"

if [[ "${MODE}" == "perf" ]]; then
  RANDOM_OUTPUT="${RANDOM_OUTPUT:-3}"
elif [[ "${MODE}" == "acc" ]]; then
  RANDOM_OUTPUT="${RANDOM_OUTPUT:-5}"
else
  echo "Unknown MODE=${MODE}, expected perf or acc"
  exit 1
fi

EXTRA_REQUEST_BODY_DEFAULT=$(printf '{"beam_width": %s, "logprobs": %s}' "${BEAM_WIDTH}" "${BEAM_WIDTH}")
EXTRA_REQUEST_BODY="${EXTRA_REQUEST_BODY:-${EXTRA_REQUEST_BODY_DEFAULT}}"

run_single_pass() {
  local phase="$1"
  local result_json_file="$2"
  local log_file="$3"

  echo "Running ${phase}, logging to ${log_file}"
  echo "[NOTICE] Ensure server --max_decode_rounds=${RANDOM_OUTPUT} for this run."
  echo "[NOTICE] disable_stream=${DISABLE_STREAM}"
  echo "[NOTICE] warmup_prompts=${WARMUP_PROMPTS}"
  echo "[NOTICE] extra_request_body=${EXTRA_REQUEST_BODY}"

  local args=(
    "${SCRIPT_DIR}/test_per.py"
    --backend "${BACKEND}"
    --dataset-name "${DATASET_NAME}"
    --random-range-ratio "${RANDOM_RANGE_RATIO}"
    --num-prompts "${NUM_PROMPT}"
    --request-rate "${REQUEST_RATE}"
    --max-concurrency "${MAX_CONCURRENCY}"
    --warmup-prompts "${WARMUP_PROMPTS}"
    --random-input-len "${input_length}"
    --random-output-len "${RANDOM_OUTPUT}"
    --host "${HOST}"
    --port "${PORT}"
    --dataset-path "${DATASET_PATH}"
    --tokenizer "${TOKENIZER_PATH}"
    --extra-request-body "${EXTRA_REQUEST_BODY}"
    --output-file "${result_json_file}"
  )

  if [[ "${DISABLE_STREAM}" == "true" ]]; then
    args+=(--disable-stream)
  fi

  "${PYTHON_BIN}" "${args[@]}" > "${log_file}" 2>&1
}

for input_length in ${INPUT_LENGTHS}; do
  TS="$(date +%Y%m%d_%H%M%S)"
  RESULT_JSON_FILE="${OUTPUT_FILE:-${LOG_DIR}/${TS}_${MODE}_model-${MODEL_NAME}_beam_width-${BEAM_WIDTH}_input-${input_length}_output-${RANDOM_OUTPUT}.json}"
  LOG_FILE="${LOG_DIR}/${TS}_${MODE}_model-${MODEL_NAME}_max_concurrent-${MAX_CONCURRENCY}_enable_aclgraph-${ENABLE_ACLGRAPH}_beam_width-${BEAM_WIDTH}_input-${input_length}_output-${RANDOM_OUTPUT}.log"
  echo "[NOTICE] full_warmup_runs=${FULL_WARMUP_RUNS}"

  for ((warmup_run = 1; warmup_run <= FULL_WARMUP_RUNS; warmup_run++)); do
    WARMUP_RESULT_JSON_FILE="${LOG_DIR}/${TS}_${MODE}_model-${MODEL_NAME}_beam_width-${BEAM_WIDTH}_input-${input_length}_output-${RANDOM_OUTPUT}_warmup-pass-${warmup_run}.json}"
    WARMUP_LOG_FILE="${LOG_DIR}/${TS}_${MODE}_model-${MODEL_NAME}_max_concurrent-${MAX_CONCURRENCY}_enable_aclgraph-${ENABLE_ACLGRAPH}_beam_width-${BEAM_WIDTH}_input-${input_length}_output-${RANDOM_OUTPUT}_warmup-pass-${warmup_run}.log}"
    run_single_pass "warmup pass ${warmup_run}/${FULL_WARMUP_RUNS}" "${WARMUP_RESULT_JSON_FILE}" "${WARMUP_LOG_FILE}"
  done

  run_single_pass "measured pass" "${RESULT_JSON_FILE}" "${LOG_FILE}"

  "${PYTHON_BIN}" - "${RESULT_JSON_FILE}" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as fp:
    result = json.load(fp)

print(f"Result JSON: {path}")
print(f"Mean E2E Latency (ms): {result['mean_e2e_latency_ms']:.2f}")
print(f"Median E2E Latency (ms): {result['median_e2e_latency_ms']:.2f}")
print(f"P99 E2E Latency (ms): {result['p99_e2e_latency_ms']:.2f}")
PY
done
