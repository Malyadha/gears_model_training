#!/usr/bin/env bash
# Run from anywhere; resolves paths relative to this YOLO bundle root.
#
# Fresh training (default): uses MODEL, EPOCHS, PROJECT, NAME, DATA_YAML.
#
# Resume from an Ultralytics run directory (folder that contains weights/last.pt):
#   RUN_DIR=runs/detect/mapillary_panoptic-3 ./run_train.sh
#   RUN_DIR=/abs/path/to/mapillary_panoptic-3 ./run_train.sh
#
# Or point directly at a checkpoint (prefer weights/last.pt so optimizer state is restored):
#   RESUME_CKPT=runs/detect/exp/weights/last.pt ./run_train.sh
#
# Optional passthrough: device=0 batch=16 ... as extra args after ./run_train.sh
set -euo pipefail
YOLO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_YAML="${DATA_YAML:-$YOLO_ROOT/data/mapillary_panoptic/dataset.yaml}"
MODEL="${MODEL:-yolo11n.pt}"
EPOCHS="${EPOCHS:-100}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-8}"
PROJECT="${PROJECT:-$YOLO_ROOT/runs/detect}"
NAME="${NAME:-mapillary_panoptic}"
# Resume: RUN_DIR = Ultralytics save dir (contains weights/); or RESUME_CKPT = path to .pt
RUN_DIR="${RUN_DIR:-}"
RESUME_CKPT="${RESUME_CKPT:-${RESUME:-}}"

if [[ ! -f "$DATA_YAML" ]]; then
  echo "Missing dataset: $DATA_YAML" >&2
  echo "Build it first: python3 $YOLO_ROOT/scripts/convert_panoptic_to_yolo.py" >&2
  exit 1
fi

# Prefer project venv to avoid broken NumPy (conda base + ~/.local is a common source).
if [[ -x "$YOLO_ROOT/.venv/bin/yolo" ]]; then
  YOLO=("$YOLO_ROOT/.venv/bin/yolo")
elif command -v yolo >/dev/null 2>&1; then
  YOLO=(yolo)
else
  echo "No yolo found. Create an isolated environment:" >&2
  echo "  cd $YOLO_ROOT && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi

resolve_existing_dir() {
  local d="$1"
  local msg="$2"
  if [[ -d "$d" ]]; then
    (cd "$d" && pwd)
    return 0
  fi
  if [[ -d "$YOLO_ROOT/$d" ]]; then
    (cd "$YOLO_ROOT/$d" && pwd)
    return 0
  fi
  echo "$msg" >&2
  return 1
}

LAST_PT=""
if [[ -n "$RESUME_CKPT" ]]; then
  if [[ -f "$RESUME_CKPT" ]]; then
    LAST_PT="$(realpath "$RESUME_CKPT")"
  elif [[ -f "$YOLO_ROOT/$RESUME_CKPT" ]]; then
    LAST_PT="$(realpath "$YOLO_ROOT/$RESUME_CKPT")"
  else
    echo "RESUME_CKPT not found: $RESUME_CKPT" >&2
    exit 1
  fi
elif [[ -n "$RUN_DIR" ]]; then
  RUN_ABS="$(resolve_existing_dir "$RUN_DIR" "RUN_DIR not found: $RUN_DIR (cwd or under $YOLO_ROOT)")"
  LAST_PT="$RUN_ABS/weights/last.pt"
  if [[ ! -f "$LAST_PT" ]]; then
    echo "No checkpoint at $LAST_PT — expected Ultralytics run folder with weights/last.pt" >&2
    exit 1
  fi
  LAST_PT="$(realpath "$LAST_PT")"
fi

if [[ -n "$LAST_PT" ]]; then
  echo "Resuming from $LAST_PT" >&2
  "${YOLO[@]}" detect train model="$LAST_PT" resume=True data="$DATA_YAML" \
    imgsz="$IMGSZ" batch="$BATCH" \
    "$@"
else
  "${YOLO[@]}" detect train data="$DATA_YAML" model="$MODEL" epochs="$EPOCHS" imgsz="$IMGSZ" \
    batch="$BATCH" project="$PROJECT" name="$NAME" \
    "$@"
fi
