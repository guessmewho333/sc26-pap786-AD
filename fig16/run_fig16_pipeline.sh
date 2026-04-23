#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_TEST_DIR="${SCRIPT_DIR}/python_test"

echo "[1/3] Running msprof test..."
cd "${PYTHON_TEST_DIR}"
msprof --application="python3 test_x_attention_with_pa_report.py"

echo "[2/3] Processing report..."
python3 report_process.py

echo "[3/3] Generating plots..."
cd "${SCRIPT_DIR}"
python3 plot_fig16.py

echo "Figure 16 pipeline completed."
