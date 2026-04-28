# YOLO11 + Mapillary Vistas (self-contained bundle)

All paths below are relative to this `yolo/` directory.

## Layout

| Path | Purpose |
|------|--------|
| `scripts/convert_panoptic_to_yolo.py` | Build YOLO labels from `../training` and `../validation` panoptic JSON + RGB |
| `scripts/run_train.sh` | Start Ultralytics `yolo detect train` with sensible defaults |
| `data/` | **Generated** — symlinks or copied RGB images + `.txt` labels + `dataset.yaml` (bulk images/labels are excluded from git; see `.gitignore`) |
| `tests/` | `pytest` for conversion helpers |
| `testing/` | `run_smoke.sh` — runs tests + reports dataset file counts if `data/` exists |
| `runs/` | **Generated** default training output (artifacts excluded from git; empty layout kept under `runs/detect/`) |

The Mapillary Vistas root is expected one level up (the repository root that contains `training/` and `validation/`). Override with `--mapillary-root`.

## Setup

Use a **dedicated venv** under `yolo/.venv` and train with `scripts/run_train.sh` (it prefers that venv’s `yolo`).  
Training from **conda `base` plus `~/.local`** often mixes NumPy 2 and older binary wheels, which triggers
`ImportError: numpy.core.multiarray failed to import` (usually inside matplotlib) during dataset checks.

```bash
cd yolo
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python scripts/verify_yolo_env.py
```

**Repair a broken user install** (only if you insist on a single global/conda env):

```bash
pip install "numpy==1.26.4" "matplotlib" --force-reinstall
```

## Build the dataset

```bash
python3 scripts/convert_panoptic_to_yolo.py
# or:  --mapillary-root /path/to/mapillary  --out data/mapillary_panoptic  --mode thing
# Add --copy-images if you cannot use symlinks
# Default `--mode all` exports every class that appears in panoptic JSON (**116** categories).
```

## Train (YOLO11)

```bash
chmod +x scripts/run_train.sh
./scripts/run_train.sh
# Environment overrides: DATA_YAML, MODEL, EPOCHS, IMGSZ, BATCH, PROJECT, NAME
```

## Tests

```bash
pytest -q
```

## Repository contents

This tree is safe to publish without dataset images, label `.txt` files, checkpoints (`.pt`), or training run logs: those paths are listed in `.gitignore`. Checked in: `dataset.yaml`, scripts, tests, and `.gitkeep` stubs under `data/mapillary_panoptic/images/{train,val}/`, `labels/{train,val}/`, and `runs/detect/`.

## Notes

- **Default `all`:** every category in `panoptic_2020.json` — **116** classes (complete panoptic set). Bboxes and class IDs come from that file only. `config_v2.0.json` lists 124 label names; the extra rows are not assigned separate IDs in the panoptic export, so they cannot be recovered from this JSON.
- **`--mode thing`:** only **70** `isthing=1` classes (fewer class dimensions, more “object-like” targets).
- COCO bboxes in `panoptic_2020.json` are converted to YOLO; RGB paths stay in `../training|validation/images/`.
