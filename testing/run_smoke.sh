#!/usr/bin/env bash
# Quick smoke: unit tests, then basic dataset health if data/ exists
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
pytest -q
DS="$ROOT/data/mapillary_panoptic"
if [[ -f "$DS/dataset.yaml" ]]; then
  n_train=$(find "$DS/labels/train" -name "*.txt" 2>/dev/null | wc -l)
  n_val=$(find "$DS/labels/val" -name "*.txt" 2>/dev/null | wc -l)
  echo "Dataset present: $DS (train label files: $n_train, val: $n_val)"
else
  echo "No dataset at $DS — run: python3 scripts/convert_panoptic_to_yolo.py"
fi
