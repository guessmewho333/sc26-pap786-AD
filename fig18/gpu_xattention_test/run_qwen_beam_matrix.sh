#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
SCENARIO="${SCENARIO:-llm}"
RESULT_ROOT="${RESULT_ROOT:-${SCRIPT_DIR}/results/qwen_beam_perf_${SCENARIO}_$(date +%Y%m%d_%H%M%S)}"
PORT="${PORT:-18990}"
HOST="${HOST:-127.0.0.1}"
START_DEVICE="${START_DEVICE:-5}"
MODE="${MODE:-perf}"
REQUEST_RATE="${REQUEST_RATE:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
NUM_PROMPT="${NUM_PROMPT:-300}"
MAX_DECODE_ROUNDS="${MAX_DECODE_ROUNDS:-3}"
REC_WORKER_MAX_CONCURRENCY="${REC_WORKER_MAX_CONCURRENCY:-1}"
DATASET_PATH="${DATASET_PATH:-${SCRIPT_DIR}/Amazon.json}"
SUMMARY_JSONL="${RESULT_ROOT}/summary.jsonl"
SUMMARY_CSV="${RESULT_ROOT}/summary.csv"
SUMMARY_XLSX="${RESULT_ROOT}/summary.xlsx"
CURRENT_PID_FILE="${RESULT_ROOT}/current_xllm.pid"

MODELS=(
  "0.6B:/export/home/limenxin1/models/Qwen3-0.6B"
  "1.7B:/export/home/limenxin1/models/Qwen3-1.7B"
  "4B:/export/home/limenxin1/models/Qwen3-4B"
)
BEAMS=(128 256 512)

mkdir -p "${RESULT_ROOT}"
: > "${SUMMARY_JSONL}"

port_in_use() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import socket
import sys
port = int(sys.argv[1])
with socket.socket() as sock:
    sock.settimeout(0.5)
    print(1 if sock.connect_ex(("127.0.0.1", port)) == 0 else 0)
PY
}

wait_for_server() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import json
import sys
import time
from urllib.request import urlopen
from urllib.error import URLError

host = sys.argv[1]
port = int(sys.argv[2])
url = f"http://{host}:{port}/v1/models"
deadline = time.time() + 900
while time.time() < deadline:
    try:
        with urlopen(url, timeout=5) as resp:
            payload = json.load(resp)
        if payload.get("data"):
            print(url)
            raise SystemExit(0)
    except Exception:
        time.sleep(5)
raise SystemExit(1)
PY
}

stop_server() {
  if [[ -f "${CURRENT_PID_FILE}" ]]; then
    while IFS= read -r pid; do
      [[ -n "${pid}" ]] || continue
      if kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
        wait "${pid}" 2>/dev/null || true
      fi
    done < "${CURRENT_PID_FILE}"
    : > "${CURRENT_PID_FILE}"
  fi
}

trap stop_server EXIT

if [[ "$(port_in_use "${PORT}")" == "1" ]]; then
  echo "Port ${PORT} is already in use; please free it or rerun with PORT=<free_port>." >&2
  exit 1
fi

for model_entry in "${MODELS[@]}"; do
  IFS=":" read -r model_label model_path <<< "${model_entry}"
  for beam in "${BEAMS[@]}"; do
    run_dir="${RESULT_ROOT}/${model_label}/beam_${beam}"
    service_log_dir="${run_dir}/service_logs"
    test_log_dir="${run_dir}/test_logs"
    result_json="${run_dir}/benchmark_result.json"
    mkdir -p "${service_log_dir}" "${test_log_dir}"

    echo "=== Running scenario=${SCENARIO} model=${model_label} beam=${beam} ==="

    stop_server

    (
      cd "${SCRIPT_DIR}"
      SCENARIO="${SCENARIO}" \
      MODEL_PATH="${model_path}" \
      BEAM_WIDTH="${beam}" \
      START_PORT="${PORT}" \
      START_DEVICE="${START_DEVICE}" \
      MAX_DECODE_ROUNDS="${MAX_DECODE_ROUNDS}" \
      REC_WORKER_MAX_CONCURRENCY="${REC_WORKER_MAX_CONCURRENCY}" \
      LOG_DIR="${service_log_dir}" \
      PID_FILE="${CURRENT_PID_FILE}" \
      bash "${SCRIPT_DIR}/start_qwen_rec.sh"
    )

    echo "Waiting for service readiness..."
    wait_for_server "${HOST}" "${PORT}"

    (
      cd "${SCRIPT_DIR}"
      TOKENIZER_PATH="${model_path}" \
      BEAM_WIDTH="${beam}" \
      HOST="${HOST}" \
      PORT="${PORT}" \
      MODE="${MODE}" \
      REQUEST_RATE="${REQUEST_RATE}" \
      MAX_CONCURRENCY="${MAX_CONCURRENCY}" \
      NUM_PROMPT="${NUM_PROMPT}" \
      DATASET_PATH="${DATASET_PATH}" \
      LOG_DIR="${test_log_dir}" \
      OUTPUT_FILE="${result_json}" \
      bash "${SCRIPT_DIR}/test.sh"
    )

    "${PYTHON_BIN}" - "${result_json}" "${SUMMARY_JSONL}" "${model_label}" "${beam}" <<'PY'
import json
import sys
from pathlib import Path

result_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
model_label = sys.argv[3]
beam = int(sys.argv[4])

with result_path.open(encoding="utf-8") as fp:
    data = json.load(fp)

data.update({
    "model_label": model_label,
    "beam_size": beam,
    "result_json": str(result_path),
})
with summary_path.open("a", encoding="utf-8") as fp:
    fp.write(json.dumps(data, ensure_ascii=False) + "\n")
PY

    stop_server
  done
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/export_qwen_beam_matrix.py" \
  --input-jsonl "${SUMMARY_JSONL}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-xlsx "${SUMMARY_XLSX}"

echo "All runs finished."
echo "Summary JSONL: ${SUMMARY_JSONL}"
echo "Summary CSV: ${SUMMARY_CSV}"
echo "Summary XLSX: ${SUMMARY_XLSX}"
