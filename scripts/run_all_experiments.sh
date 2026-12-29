#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_main_repro.sh outcome_only naive_shaped base_rl
python -m src.eval.plot_results
