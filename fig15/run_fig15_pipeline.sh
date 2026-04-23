#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/2] Running Fig.15 memory benchmark..."
cd "${SCRIPT_DIR}"
bash "${SCRIPT_DIR}/run_qwen_memory_matrix.sh"

echo "[2/2] Generating figures..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/fig15a.py"
"${PYTHON_BIN}" "${SCRIPT_DIR}/fig15b.py"

echo "Figure 15 pipeline completed."
