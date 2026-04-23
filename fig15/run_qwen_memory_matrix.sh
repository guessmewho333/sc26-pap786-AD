#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${SCRIPT_DIR}/../fig13/hc_xattention_test"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-/home/zhangshen/models/Qwen3-4B}"
MODEL_LABEL="${MODEL_LABEL:-4B}"
HOST="${HOST:-127.0.0.1}"
PORT_BASE="${PORT_BASE:-19090}"
START_DEVICE="${START_DEVICE:-0}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-5717}"
SCENARIO="${SCENARIO:-rec}"
MODE="${MODE:-perf}"
REQUEST_RATE="${REQUEST_RATE:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
NUM_PROMPT="${NUM_PROMPT:-300}"
MAX_DECODE_ROUNDS="${MAX_DECODE_ROUNDS:-3}"
REC_WORKER_MAX_CONCURRENCY="${REC_WORKER_MAX_CONCURRENCY:-1}"
MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.8}"
MAX_CACHE_SIZE="${MAX_CACHE_SIZE:-500000}"
ENABLE_GRAPH="${ENABLE_GRAPH:-false}"
ENABLE_GRAPH_MODE_DECODE_NO_PADDING="${ENABLE_GRAPH_MODE_DECODE_NO_PADDING:-false}"
ENABLE_REC_FAST_SAMPLER="${ENABLE_REC_FAST_SAMPLER:-true}"
ENABLE_TOPK_SORTED="${ENABLE_TOPK_SORTED:-false}"
COMMUNICATION_BACKEND="${COMMUNICATION_BACKEND:-hccl}"
DATASET_PATH="${DATASET_PATH:-${TEST_DIR}/Amazon.json}"
RESULT_ROOT="${RESULT_ROOT:-${SCRIPT_DIR}/results/qwen4b_fig15_memory_${SCENARIO}_npu_$(date +%Y%m%d_%H%M%S)}"
SUMMARY_JSONL="${RESULT_ROOT}/summary.jsonl"
SUMMARY_CSV="${RESULT_ROOT}/summary.csv"
FIG15A_CSV="${RESULT_ROOT}/fig15a_xllm_memory.csv"
FIG15B_CSV="${RESULT_ROOT}/fig15b_xllm_memory.csv"
CURRENT_PID_FILE="${RESULT_ROOT}/current_xllm.pid"
CURRENT_MONITOR_PID_FILE="${RESULT_ROOT}/current_monitor.pid"
MEMORY_POLL_INTERVAL_SEC="${MEMORY_POLL_INTERVAL_SEC:-1}"
NPU_SMI_COMMAND="${NPU_SMI_COMMAND:-npu-smi info}"

# Fig.15 uses a fixed input-length sweep across beam width and
# a fixed beam-width sweep across input length.
FIXED_INPUT_LENGTH="${FIXED_INPUT_LENGTH:-50}"
FIXED_BEAM_WIDTH="${FIXED_BEAM_WIDTH:-256}"
BEAMS=(128 256 512)
INPUT_LENGTHS=(500 1000 2000 3000)

mkdir -p "${RESULT_ROOT}"
: > "${SUMMARY_JSONL}"
: > "${CURRENT_PID_FILE}"
: > "${CURRENT_MONITOR_PID_FILE}"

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

wait_for_port_release() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import socket
import sys
import time

port = int(sys.argv[1])
deadline = time.time() + 120
while time.time() < deadline:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        if sock.connect_ex(("127.0.0.1", port)) != 0:
            raise SystemExit(0)
    time.sleep(1)
raise SystemExit(1)
PY
}

wait_for_server() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import json
import sys
import time
from urllib.request import urlopen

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

stop_memory_monitor() {
  if [[ -f "${CURRENT_MONITOR_PID_FILE}" ]]; then
    while IFS= read -r pid; do
      [[ -n "${pid}" ]] || continue
      if kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
        wait "${pid}" 2>/dev/null || true
      fi
    done < "${CURRENT_MONITOR_PID_FILE}"
    : > "${CURRENT_MONITOR_PID_FILE}"
  fi
}

start_memory_monitor() {
  local device="$1"
  local trace_csv="$2"
  local summary_json="$3"

  "${PYTHON_BIN}" - "${device}" "${trace_csv}" "${summary_json}" "${MEMORY_POLL_INTERVAL_SEC}" "${NPU_SMI_COMMAND}" <<'PY' &
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

device_id = str(int(sys.argv[1]))
trace_csv = sys.argv[2]
summary_json = sys.argv[3]
poll_interval = float(sys.argv[4])
command = sys.argv[5]

stop_requested = False


def handle_stop(signum, frame):
    del frame
    global stop_requested
    stop_requested = True


signal.signal(signal.SIGTERM, handle_stop)
signal.signal(signal.SIGINT, handle_stop)


def to_mb(value: float, unit: str) -> float:
    unit = unit.lower()
    if unit in {"gb", "gib"}:
        return value * 1024.0
    return value


def line_mentions_device(line: str) -> bool:
    patterns = [
        rf"(?:^|\|)\s*{re.escape(device_id)}\s*(?:\||$)",
        rf"\bdevice(?:_id)?\s*[:=]\s*{re.escape(device_id)}\b",
        rf"\bnpu\s*{re.escape(device_id)}\b",
        rf"\bchip\s*{re.escape(device_id)}\b",
    ]
    return any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in patterns)


memory_pair_pattern = re.compile(
    r"(?P<used>\d+(?:\.\d+)?)\s*/\s*(?P<total>\d+(?:\.\d+)?)\s*(?P<unit>MiB|MB|GiB|GB)",
    flags=re.IGNORECASE,
)

used_only_patterns = [
    re.compile(
        r"(?:memory|hbm)[^0-9]{0,20}(?:used|usage)?[^0-9]{0,10}(?P<used>\d+(?:\.\d+)?)\s*(?P<unit>MiB|MB|GiB|GB)",
        flags=re.IGNORECASE,
    ),
]


def extract_used_mb(text: str) -> float | None:
    lines = text.splitlines()
    candidates = []
    for index, line in enumerate(lines):
        if not line_mentions_device(line):
            continue
        window = " ".join(lines[index : min(index + 3, len(lines))])
        for match in memory_pair_pattern.finditer(window):
            used = float(match.group("used"))
            total = float(match.group("total"))
            if total >= used:
                candidates.append(to_mb(used, match.group("unit")))
        for pattern in used_only_patterns:
            match = pattern.search(window)
            if match:
                candidates.append(to_mb(float(match.group("used")), match.group("unit")))
    if candidates:
        return max(candidates)

    fallback = []
    for match in memory_pair_pattern.finditer(text):
        used = float(match.group("used"))
        total = float(match.group("total"))
        if total >= used:
            fallback.append(to_mb(used, match.group("unit")))
    if len(fallback) == 1:
        return fallback[0]
    return None


samples = []
errors = []
os.makedirs(os.path.dirname(trace_csv), exist_ok=True)

with open(trace_csv, "w", newline="", encoding="utf-8") as trace_fp:
    writer = csv.writer(trace_fp)
    writer.writerow(["timestamp_utc", "used_mb"])

    while not stop_requested:
        timestamp = datetime.now(timezone.utc).isoformat()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                stderr = proc.stderr.strip() or proc.stdout.strip()
                errors.append(f"command failed with code {proc.returncode}: {stderr}")
            else:
                used_mb = extract_used_mb(proc.stdout)
                if used_mb is None:
                    snippet = " ".join(proc.stdout.splitlines()[:20])
                    errors.append(f"unable to parse memory usage for device {device_id}: {snippet}")
                else:
                    writer.writerow([timestamp, f"{used_mb:.2f}"])
                    trace_fp.flush()
                    samples.append(used_mb)
        except Exception as exc:  # pragma: no cover - runtime environment dependent
            errors.append(str(exc))

        if stop_requested:
            break
        time.sleep(poll_interval)

summary = {
    "device_id": int(device_id),
    "sample_count": len(samples),
    "peak_used_mb": round(max(samples), 2) if samples else None,
    "peak_used_gb": round(max(samples) / 1024.0, 4) if samples else None,
    "last_used_mb": round(samples[-1], 2) if samples else None,
    "poll_interval_sec": poll_interval,
    "command": command,
}
if errors:
    summary["errors"] = errors[-10:]

with open(summary_json, "w", encoding="utf-8") as fp:
    json.dump(summary, fp, ensure_ascii=False, indent=2)
PY
  echo $! > "${CURRENT_MONITOR_PID_FILE}"
}

trap 'stop_memory_monitor; stop_server' EXIT

run_index=0

run_case() {
  local group="$1"
  local case_label="$2"
  local beam="$3"
  local input_length="$4"

  local port=$((PORT_BASE + run_index))
  local master_port=$((MASTER_PORT_BASE + run_index))
  local master_node_addr="127.0.0.1:${master_port}"
  local run_dir="${RESULT_ROOT}/${group}/${case_label}"
  local service_log_dir="${run_dir}/service_logs"
  local test_log_dir="${run_dir}/test_logs"
  local result_json="${run_dir}/benchmark_result.json"
  local memory_trace_csv="${run_dir}/memory_trace.csv"
  local memory_summary_json="${run_dir}/memory_summary.json"
  mkdir -p "${service_log_dir}" "${test_log_dir}"

  echo "=== Running group=${group} case=${case_label} beam=${beam} input_length=${input_length} ==="

  stop_memory_monitor
  stop_server
  if ! wait_for_port_release "${port}"; then
    echo "Port ${port} is still in use after stopping previous server." >&2
    exit 1
  fi
  if [[ "$(port_in_use "${port}")" == "1" ]]; then
    echo "Port ${port} is already in use; please free it or rerun with PORT_BASE=<free_port>." >&2
    exit 1
  fi

  start_memory_monitor "${START_DEVICE}" "${memory_trace_csv}" "${memory_summary_json}"

  (
    cd "${TEST_DIR}"
    SCENARIO="${SCENARIO}" \
    MODEL_PATH="${MODEL_PATH}" \
    BEAM_WIDTH="${beam}" \
    START_PORT="${port}" \
    START_DEVICE="${START_DEVICE}" \
    MASTER_NODE_ADDR="${master_node_addr}" \
    MAX_DECODE_ROUNDS="${MAX_DECODE_ROUNDS}" \
    REC_WORKER_MAX_CONCURRENCY="${REC_WORKER_MAX_CONCURRENCY}" \
    MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION}" \
    MAX_CACHE_SIZE="${MAX_CACHE_SIZE}" \
    ENABLE_GRAPH="${ENABLE_GRAPH}" \
    ENABLE_GRAPH_MODE_DECODE_NO_PADDING="${ENABLE_GRAPH_MODE_DECODE_NO_PADDING}" \
    ENABLE_REC_FAST_SAMPLER="${ENABLE_REC_FAST_SAMPLER}" \
    ENABLE_TOPK_SORTED="${ENABLE_TOPK_SORTED}" \
    COMMUNICATION_BACKEND="${COMMUNICATION_BACKEND}" \
    LOG_DIR="${service_log_dir}" \
    PID_FILE="${CURRENT_PID_FILE}" \
    bash "${TEST_DIR}/start_qwen_rec.sh"
  )

  echo "Waiting for service readiness..."
  if ! wait_for_server "${HOST}" "${port}"; then
    stop_memory_monitor
    echo "Service failed to become ready. Last log lines:" >&2
    tail -n 120 "${service_log_dir}/node_0.log" >&2 || true
    exit 1
  fi

  (
    cd "${TEST_DIR}"
    TOKENIZER_PATH="${MODEL_PATH}" \
    BEAM_WIDTH="${beam}" \
    HOST="${HOST}" \
    PORT="${port}" \
    MODE="${MODE}" \
    REQUEST_RATE="${REQUEST_RATE}" \
    MAX_CONCURRENCY="${MAX_CONCURRENCY}" \
    NUM_PROMPT="${NUM_PROMPT}" \
    DATASET_PATH="${DATASET_PATH}" \
    INPUT_LENGTHS="${input_length}" \
    LOG_DIR="${test_log_dir}" \
    OUTPUT_FILE="${result_json}" \
    bash "${TEST_DIR}/test.sh"
  )

  stop_memory_monitor

  "${PYTHON_BIN}" - "${result_json}" "${memory_summary_json}" "${SUMMARY_JSONL}" "${MODEL_LABEL}" "${group}" "${case_label}" "${beam}" "${input_length}" <<'PY'
import json
import sys
from pathlib import Path

result_path = Path(sys.argv[1])
memory_summary_path = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
model_label = sys.argv[4]
group = sys.argv[5]
case_label = sys.argv[6]
beam = int(sys.argv[7])
input_length = int(sys.argv[8])

with result_path.open(encoding="utf-8") as fp:
    benchmark = json.load(fp)
with memory_summary_path.open(encoding="utf-8") as fp:
    memory = json.load(fp)

peak_used_mb = memory.get("peak_used_mb")
if peak_used_mb is None:
    raise SystemExit(
        f"failed to collect peak memory for group={group}, case={case_label}; "
        f"memory summary: {memory_summary_path}"
    )

record = dict(benchmark)
record.update(
    {
        "model_label": model_label,
        "experiment_group": group,
        "case_label": case_label,
        "beam_size": beam,
        "input_length": input_length,
        "peak_memory_mb": round(float(peak_used_mb), 2),
        "peak_memory_gb": round(float(memory["peak_used_gb"]), 4),
        "memory_sample_count": int(memory.get("sample_count", 0)),
        "memory_trace_csv": str(memory_summary_path.with_name("memory_trace.csv")),
        "memory_summary_json": str(memory_summary_path),
        "result_json": str(result_path),
    }
)

with summary_path.open("a", encoding="utf-8") as fp:
    fp.write(json.dumps(record, ensure_ascii=False) + "\n")

print(
    f"[MEMORY] group={group} case={case_label} beam={beam} input_length={input_length} "
    f"peak={record['peak_memory_gb']:.2f} GB"
)
PY

  stop_server
  run_index=$((run_index + 1))
}

for beam in "${BEAMS[@]}"; do
  run_case "fixed_input_length" "beam_${beam}" "${beam}" "${FIXED_INPUT_LENGTH}"
done

for input_length in "${INPUT_LENGTHS[@]}"; do
  run_case "fixed_beam_width" "input_${input_length}" "${FIXED_BEAM_WIDTH}" "${input_length}"
done

"${PYTHON_BIN}" - "${SUMMARY_JSONL}" "${SUMMARY_CSV}" "${FIG15A_CSV}" "${FIG15B_CSV}" <<'PY'
import csv
import json
import sys
from pathlib import Path

summary_jsonl = Path(sys.argv[1])
summary_csv = Path(sys.argv[2])
fig15a_csv = Path(sys.argv[3])
fig15b_csv = Path(sys.argv[4])

rows = []
with summary_jsonl.open(encoding="utf-8") as fp:
    for line in fp:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

rows.sort(key=lambda item: (item["experiment_group"], item["beam_size"], item["input_length"]))

summary_csv.parent.mkdir(parents=True, exist_ok=True)
with summary_csv.open("w", newline="", encoding="utf-8") as fp:
    writer = csv.writer(fp)
    writer.writerow(
        [
            "experiment_group",
            "case_label",
            "model_label",
            "beam_size",
            "input_length",
            "peak_memory_mb",
            "peak_memory_gb",
            "mean_e2e_latency_ms",
            "median_e2e_latency_ms",
            "p99_e2e_latency_ms",
            "result_json",
            "memory_trace_csv",
            "memory_summary_json",
        ]
    )
    for item in rows:
        writer.writerow(
            [
                item["experiment_group"],
                item["case_label"],
                item["model_label"],
                item["beam_size"],
                item["input_length"],
                item["peak_memory_mb"],
                item["peak_memory_gb"],
                round(float(item["mean_e2e_latency_ms"]), 2),
                round(float(item["median_e2e_latency_ms"]), 2),
                round(float(item["p99_e2e_latency_ms"]), 2),
                item["result_json"],
                item["memory_trace_csv"],
                item["memory_summary_json"],
            ]
        )

fixed_input_rows = [item for item in rows if item["experiment_group"] == "fixed_input_length"]
fixed_input_rows.sort(key=lambda item: item["beam_size"])
with fig15a_csv.open("w", newline="", encoding="utf-8") as fp:
    writer = csv.writer(fp)
    writer.writerow(["Framework", "Beam Width", "Input Length", "Memory (GB)"])
    for item in fixed_input_rows:
        writer.writerow(["xLLM", item["beam_size"], item["input_length"], item["peak_memory_gb"]])

fixed_beam_rows = [item for item in rows if item["experiment_group"] == "fixed_beam_width"]
fixed_beam_rows.sort(key=lambda item: item["input_length"])
with fig15b_csv.open("w", newline="", encoding="utf-8") as fp:
    writer = csv.writer(fp)
    writer.writerow(["Framework", "Beam Width", "Input Length", "Memory (GB)"])
    for item in fixed_beam_rows:
        writer.writerow(["xLLM", item["beam_size"], item["input_length"], item["peak_memory_gb"]])

print(f"Wrote summary CSV: {summary_csv}")
print(f"Wrote Fig15a CSV: {fig15a_csv}")
print(f"Wrote Fig15b CSV: {fig15b_csv}")
print("Peak memory summary:")
for item in rows:
    print(
        f"  {item['experiment_group']:<18} beam={item['beam_size']:<3} "
        f"input={item['input_length']:<4} peak={item['peak_memory_gb']:.2f} GB"
    )
PY

echo "All Fig.15 runs finished."
echo "Summary JSONL: ${SUMMARY_JSONL}"
echo "Summary CSV: ${SUMMARY_CSV}"
echo "Fig15a CSV: ${FIG15A_CSV}"
echo "Fig15b CSV: ${FIG15B_CSV}"
