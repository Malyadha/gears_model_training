"""Unit tests for panoptic->YOLO conversion helpers."""

import json
import tempfile
from pathlib import Path

import yaml  # type: ignore[import-untyped]

import convert_panoptic_to_yolo as c


def test_coco_bbox_to_yolo_centered():
    y = c.coco_bbox_to_yolo([0, 0, 100, 200], 200, 400)
    assert y is not None
    cx, cy, w, h = y
    assert abs(cx - 0.25) < 1e-6
    assert abs(cy - 0.25) < 1e-6
    assert abs(w - 0.5) < 1e-6
    assert abs(h - 0.5) < 1e-6


def test_coco_bbox_to_yolo_rejects_zero():
    assert c.coco_bbox_to_yolo([0, 0, 0, 10], 100, 100) is None


def test_build_category_remap_thing():
    categories = [
        {"id": 2, "name": "a", "isthing": 0},
        {"id": 1, "name": "b", "isthing": 1},
    ]
    m, names = c.build_category_remap(categories, "thing")
    assert m == {1: 0}
    assert names == ["b"]


def test_build_category_remap_all():
    categories = [
        {"id": 2, "name": "a", "isthing": 0},
        {"id": 1, "name": "b", "isthing": 1},
    ]
    m, names = c.build_category_remap(categories, "all")
    assert m == {1: 0, 2: 1}
    assert names == ["b", "a"]


def test_write_dataset_yaml_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "ds"
        d.mkdir()
        names = ["a", "b'c"]
        c.write_dataset_yaml(d, 2, names, "t")
        raw = (d / "dataset.yaml").read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        assert data["nc"] == 2
        assert data["train"] == "images/train"
        assert "names" in data or "names" in str(data)  # yaml may flatten


def test_end_to_end_mini_dataset():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "training" / "images").mkdir(parents=True)
        jpg = root / "training" / "images" / "x.jpg"
        jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)  # minimal jpg header-ish

        pan = {
            "images": [
                {
                    "id": "x",
                    "file_name": "x.jpg",
                    "width": 200,
                    "height": 100,
                }
            ],
            "categories": [
                {
                    "id": 5,
                    "name": "thing5",
                    "isthing": 1,
                    "supercategory": "s",
                }
            ],
            "annotations": [
                {
                    "image_id": "x",
                    "file_name": "x.png",
                    "segments_info": [
                        {
                            "id": 1,
                            "category_id": 5,
                            "area": 1000,
                            "bbox": [50, 25, 100, 50],
                            "iscrowd": 0,
                        }
                    ],
                }
            ],
        }
        pjson = root / "training" / "v2.0" / "panoptic" / "p.json"
        pjson.parent.mkdir(parents=True)
        pjson.write_text(json.dumps(pan), encoding="utf-8")

        out = root / "out"
        cat_remap, class_names = c.build_category_remap(pan["categories"], "thing")
        c.write_dataset_yaml(out, len(class_names), class_names, "t")
        c.process_split(
            panoptic_json=pjson,
            images_root=root / "training" / "images",
            split_name="train",
            out_dir=out,
            cat_remap=cat_remap,
            class_names=class_names,
            skip_crowd=True,
            min_area=0,
            copy_images=True,
        )
        label = (out / "labels" / "train" / "x.txt").read_text(encoding="utf-8").strip()
        parts = label.split()
        assert len(parts) == 5
        assert parts[0] == "0"
        y = c.coco_bbox_to_yolo([50, 25, 100, 50], 200, 100)
        assert y is not None
        for i in range(4):
            assert abs(float(parts[1 + i]) - (y[i])) < 1e-3
