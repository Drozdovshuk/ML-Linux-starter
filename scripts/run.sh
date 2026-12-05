#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/run.sh <DATA_CSV> <SEED> <RESULTS_DIR> [CONFIG_JSON]" >&2
  exit 1
fi

DATA_CSV="$1"
SEED="$2"
RESULTS_DIR="$3"
CONFIG_JSON="${4:-configs/baseline.json}"

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer" >&2
  exit 1
fi

if [ ! -f "$DATA_CSV" ]; then
  echo "Dataset file not found: $DATA_CSV" >&2
  exit 1
fi

if [ ! -f "$CONFIG_JSON" ]; then
  echo "Config file not found: $CONFIG_JSON" >&2
  exit 1
fi

RUN_NAME="$(basename "$RESULTS_DIR")"
MODELS_DIR="models/${RUN_NAME}"
UV_BIN="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

"$UV_BIN" run --locked python -m bc_lab.train \
  --data "$DATA_CSV" \
  --config "$CONFIG_JSON" \
  --seed "$SEED" \
  --results-dir "$RESULTS_DIR" \
  --models-dir "$MODELS_DIR"
