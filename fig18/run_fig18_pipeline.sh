#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${SCRIPT_DIR}/gpu_xattention_test"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/2] Running GPU beam matrix benchmark..."
cd "${TEST_DIR}"
bash "${TEST_DIR}/run_qwen_beam_matrix.sh"

echo "[2/2] Generating figure..."
cd "${SCRIPT_DIR}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/fig18.py"

echo "Figure 18 pipeline completed."
