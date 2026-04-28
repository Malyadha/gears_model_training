#!/usr/bin/env python3
"""
Build a YOLO detection dataset from Mapillary Vistas v2.0 panoptic JSON + RGB images.

Default layout expects this repository structure:
  <mapillary_root>/{training,validation}/images/*.jpg
  <mapillary_root>/{training,validation}/v2.0/panoptic/panoptic_2020.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(x, **kwargs):
        return x


def coco_bbox_to_yolo(
    bbox: list[int | float], img_w: int, img_h: int
) -> tuple[float, float, float, float] | None:
    """COCO [x, y, w, h] (top-left) to YOLO normalized cx, cy, w, h."""
    if len(bbox) != 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return None
    cx = (float(x) + float(w) / 2.0) / float(img_w)
    cy = (float(y) + float(h) / 2.0) / float(img_h)
    nw = float(w) / float(img_w)
    nh = float(h) / float(img_h)
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and nw > 0 and nh > 0):
        return None
    # allow slight overflow from floating point, clamp
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    nw = min(nw, 1.0)
    nh = min(nh, 1.0)
    return (cx, cy, nw, nh)


def build_category_remap(
    categories: list[dict[str, Any]], mode: str
) -> tuple[dict[int, int], list[str]]:
    """
    Returns map panoptic category_id -> YOLO class index, and list of class names
    in YOLO index order.
    """
    selected: list[tuple[int, str]] = []
    for c in categories:
        cid = int(c["id"])
        name = str(c.get("name", f"id_{cid}"))
        if mode == "thing":
            if c.get("isthing") == 1:
                selected.append((cid, name))
        elif mode == "all":
            selected.append((cid, name))
        else:
            raise ValueError("mode must be 'thing' or 'all'")
    selected.sort(key=lambda t: t[0])
    remap = {cid: i for i, (cid, _) in enumerate(selected)}
    names = [n for _, n in selected]
    return remap, names


def write_dataset_yaml(
    out_dir: Path, nc: int, names: list[str], dataset_name: str
) -> None:
    """
    Ultralytics-friendly dataset.yaml.
    We omit the top-level 'path' key: Ultralytics resolves the dataset root as the
    directory containing this file (see check_det_dataset), so the same yaml works
    if the data folder is moved or copied to another machine.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"# {dataset_name}",
        "# path: omitted on purpose (root = this file's directory; portable after copy/move).",
        "train: images/train",
        "val: images/val",
        f"nc: {nc}",
        "names:",
    ]
    for i, n in enumerate(names):
        # YAML-safe single quotes
        safe = n.replace("'", "''")
        lines.append(f"  {i}: '{safe}'")
    (out_dir / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def link_or_copy_rgb(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        import shutil

        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def process_split(
    *,
    panoptic_json: Path,
    images_root: Path,
    split_name: str,
    out_dir: Path,
    cat_remap: dict[int, int],
    class_names: list[str],
    skip_crowd: bool,
    min_area: int,
    copy_images: bool,
) -> tuple[int, int, int]:
    """
    Returns (n_images, n_labels_non_empty, n_segments_written).
    """
    with open(panoptic_json, encoding="utf-8") as f:
        data = json.load(f)

    ann_by_id: dict[str, dict[str, Any]] = {
        a["image_id"]: a for a in data["annotations"]
    }
    n_seg = 0
    n_nonempty = 0
    n_missing_rgb = 0

    image_entries = data["images"]
    labels_dir = out_dir / "labels" / split_name
    img_out_dir = out_dir / "images" / split_name
    labels_dir.mkdir(parents=True, exist_ok=True)
    img_out_dir.mkdir(parents=True, exist_ok=True)

    for im in tqdm(image_entries, desc=f"{split_name} images"):
        image_id = str(im["id"])
        w, h = int(im["width"]), int(im["height"])
        jpg_name = str(im.get("file_name", f"{image_id}.jpg"))
        rgb = images_root / jpg_name
        if not rgb.is_file():
            n_missing_rgb += 1
            continue

        ann = ann_by_id.get(image_id)
        lines: list[str] = []
        if ann and "segments_info" in ann:
            for seg in ann["segments_info"]:
                if skip_crowd and seg.get("iscrowd", 0) == 1:
                    continue
                cat_id = int(seg["category_id"])
                if cat_id not in cat_remap:
                    continue
                area = int(seg.get("area", 0))
                if area < min_area:
                    continue
                bbox = seg.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                y = coco_bbox_to_yolo(bbox, w, h)
                if y is None:
                    continue
                cls = cat_remap[cat_id]
                cx, cy, bw, bh = y
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                n_seg += 1

        stem = Path(jpg_name).stem
        label_path = labels_dir / f"{stem}.txt"
        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        if lines:
            n_nonempty += 1

        link_or_copy_rgb(rgb, img_out_dir / jpg_name, copy_images)

    if n_missing_rgb:
        print(
            f"Warning: {n_missing_rgb} images skipped (RGB not found under {images_root})",
            file=sys.stderr,
        )
    return len(image_entries) - n_missing_rgb, n_nonempty, n_seg


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    yolo_root = script_dir.parent
    default_mapillary = yolo_root.parent

    p = argparse.ArgumentParser(description="Mapillary panoptic -> YOLO labels")
    p.add_argument(
        "--mapillary-root",
        type=Path,
        default=default_mapillary,
        help="Mapillary Vistas root (parent of training/ and validation/)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=yolo_root / "data" / "mapillary_panoptic",
        help="Output directory (images/train, labels/train, ...)",
    )
    p.add_argument(
        "--mode",
        choices=("thing", "all"),
        default="all",
        help="all= every panoptic class (default), thing=isthing=1 only (70 classes)",
    )
    p.add_argument(
        "--copy-images", action="store_true", help="Copy instead of symlink RGB"
    )
    p.add_argument(
        "--skip-crowd", action="store_true", default=True, help="Ignore iscrowd=1"
    )
    p.add_argument("--no-skip-crowd", action="store_false", dest="skip_crowd")
    p.add_argument(
        "--min-area", type=int, default=0, help="Min segment area in pixels"
    )
    args = p.parse_args()

    root: Path = args.mapillary_root.resolve()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_json = root / "training" / "v2.0" / "panoptic" / "panoptic_2020.json"
    val_json = root / "validation" / "v2.0" / "panoptic" / "panoptic_2020.json"
    for fpath in (train_json, val_json):
        if not fpath.is_file():
            print(f"Missing: {fpath}", file=sys.stderr)
            return 1

    with open(train_json, encoding="utf-8") as f:
        train_data = json.load(f)
    cat_remap, class_names = build_category_remap(train_data["categories"], args.mode)
    nc = len(class_names)
    if nc == 0:
        print("No categories selected.", file=sys.stderr)
        return 1

    print(
        f"Mode={args.mode} classes={nc} output={out_dir} mapillary={root}",
    )

    write_dataset_yaml(
        out_dir, nc, class_names, "Mapillary Vistas v2.0 (panoptic bboxes)"
    )

    t_img, t_nonempty, t_seg = process_split(
        panoptic_json=train_json,
        images_root=root / "training" / "images",
        split_name="train",
        out_dir=out_dir,
        cat_remap=cat_remap,
        class_names=class_names,
        skip_crowd=args.skip_crowd,
        min_area=args.min_area,
        copy_images=args.copy_images,
    )
    v_img, v_nonempty, v_seg = process_split(
        panoptic_json=val_json,
        images_root=root / "validation" / "images",
        split_name="val",
        out_dir=out_dir,
        cat_remap=cat_remap,
        class_names=class_names,
        skip_crowd=args.skip_crowd,
        min_area=args.min_area,
        copy_images=args.copy_images,
    )

    print(
        f"Train: {t_img} images, {t_nonempty} with >=1 label, {t_seg} segments. "
        f"Val: {v_img} images, {v_nonempty} with >=1 label, {v_seg} segments."
    )
    print(f"Wrote {out_dir / 'dataset.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
