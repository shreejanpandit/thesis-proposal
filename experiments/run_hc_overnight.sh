#!/usr/bin/env bash
# Overnight HC regen — safe to stop (Ctrl+C) and rerun; never touches alg outputs.
set -euo pipefail
cd "$(dirname "$0")"

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$LOG_DIR/hc_overnight_${STAMP}.log"

export OLLAMA_KEEP_ALIVE=24h
export OLLAMA_NUM_PARALLEL=1

echo "=== HC overnight regen ===" | tee "$LOG"
echo "log: $LOG" | tee -a "$LOG"
echo "started: $(date)" | tee -a "$LOG"

if [[ ! -x .venv/bin/python ]]; then
  echo "ERROR: run: python -m venv .venv && .venv/bin/pip install -r requirements.txt" | tee -a "$LOG"
  exit 1
fi

.venv/bin/python run_eval_alg.py --split hc --preflight 2>&1 | tee -a "$LOG"

# regen-only: no embedding model loaded (saves RAM next to Ollama)
exec caffeinate -dims .venv/bin/python run_eval_alg.py \
  --split hc \
  --skip-existing \
  --regen-only \
  "$@" \
  2>&1 | tee -a "$LOG"
