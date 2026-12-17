"""Офлайн-тесты для ml/data/convert_coco_to_yolo.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ml.data.convert_coco_to_yolo import (
    DETECT_CLASSES,
    SEGMENT_CLASSES,
    coco_bbox_to_yolo,
    coco_polygon_to_yolo,
    convert_coco_dataset,
    load_class_map,
    main,
)
from shared.contracts import DefectType


def _write_dummy_image(path: Path, content: bytes = b"fake-jpeg") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_coco_bbox_to_yolo_clipping_and_degenerate() -> None:
    # Нормальный бокс
    res = coco_bbox_to_yolo([100.0, 50.0, 200.0, 100.0], 1000, 500)
    assert res == pytest.approx((0.2, 0.2, 0.2, 0.2))

    # Выходящий за границы кадра: x=-50, y=400, w=150, h=200 -> [0..100, 400..500]
    clipped = coco_bbox_to_yolo([-50.0, 400.0, 150.0, 200.0], 1000, 500)
    assert clipped == pytest.approx((0.05, 0.9, 0.1, 0.2))

    # Вырожденные и полностью вне кадра боксы
    assert coco_bbox_to_yolo([10.0, 10.0, 0.0, 20.0], 100, 100) is None
    assert coco_bbox_to_yolo([10.0, 10.0, 20.0, -5.0], 100, 100) is None
    assert coco_bbox_to_yolo([-100.0, 10.0, 50.0, 20.0], 100, 100) is None
    assert coco_bbox_to_yolo([150.0, 10.0, 50.0, 20.0], 100, 100) is None
    assert coco_bbox_to_yolo([10.0, 10.0, 20.0, 20.0], 0, 100) is None


def test_coco_polygon_to_yolo_clipping_and_invalid() -> None:
    poly = [-10.0, 25.0, 50.0, 120.0, 110.0, 50.0]
    res = coco_polygon_to_yolo(poly, 100, 100)
    assert res == pytest.approx([0.0, 0.25, 0.5, 1.0, 1.0, 0.5])

    # < 3 точек (< 6 чисел) и нечетное число координат
    assert coco_polygon_to_yolo([10.0, 10.0, 20.0, 20.0], 100, 100) is None
    assert coco_polygon_to_yolo([10.0, 10.0, 20.0, 20.0, 30.0], 100, 100) is None


def test_detect_mode_all_classes_and_class_map(tmp_path: Path) -> None:
    assert tuple(d.value for d in DefectType) == DETECT_CLASSES
    assert DETECT_CLASSES == (
        "whitening",
        "corner_wear",
        "edge_wear",
        "scratch",
        "print_line",
        "dent",
        "crease",
        "stain",
    )

    images_dir = tmp_path / "raw_images"
    _write_dummy_image(images_dir / "sub" / "card_01.jpg")

    class_map_path = tmp_path / "class_map.json"
    class_map_path.write_text(
        json.dumps({"Corner Damage": "corner_wear", "ink_stain": "stain"}),
        encoding="utf-8",
    )

    categories = [
        {"id": 10, "name": "Whitening"},
        {"id": 11, "name": "Corner Damage"},
        {"id": 12, "name": "edge-wear"},
        {"id": 13, "name": "scratch"},
        {"id": 14, "name": "Print Line"},
        {"id": 15, "name": "dent"},
        {"id": 16, "name": "crease"},
        {"id": 17, "name": "ink_stain"},
        {"id": 99, "name": "unknown_label"},
    ]
    annotations = [
        {"id": idx + 1, "image_id": 1, "category_id": 10 + idx, "bbox": [10, 20, 100, 200]}
        for idx in range(8)
    ] + [
        {"id": 99, "image_id": 1, "category_id": 99, "bbox": [10, 20, 50, 50]},
        {"id": 100, "image_id": 1, "category_id": 10, "bbox": [10, 20, 0, 50]},
    ]
    coco = {
        "images": [{"id": 1, "file_name": "sub/card_01.jpg", "width": 1000, "height": 2000}],
        "annotations": annotations,
        "categories": categories,
    }
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    output_dir = tmp_path / "yolo_detect"
    report_path = tmp_path / "report.jsonl"
    summary = convert_coco_dataset(
        coco_json=coco_path,
        images_dir=images_dir,
        output_dir=output_dir,
        task="detect",
        split="val",
        class_map=load_class_map(class_map_path),
        report_path=report_path,
    )

    assert summary.task == "detect"
    assert summary.split == "val"
    assert summary.total_images == 1
    assert summary.converted_images == 1
    assert summary.annotations_written == 8
    assert summary.annotations_skipped == 2
    assert summary.unknown_categories == {"unknown_label": 1}
    assert all(summary.class_counts[name] == 1 for name in DETECT_CLASSES)

    label_file = output_dir / "labels" / "val" / "card_01.txt"
    lines = label_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 8
    assert [int(line.split()[0]) for line in lines] == list(range(8))
    assert lines[0] == "0 0.060000 0.060000 0.100000 0.100000"

    data_cfg = yaml.safe_load((output_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_cfg["val"] == "images/val"
    assert data_cfg["nc"] == 8
    assert data_cfg["names"] == {idx: name for idx, name in enumerate(DETECT_CLASSES)}

    report_lines = [
        json.loads(line) for line in report_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(report_lines) == 1
    assert report_lines[0]["status"] == "converted"
    assert report_lines[0]["annotations_written"] == 8
    assert report_lines[0]["annotations_skipped"] == 2


def test_segment_mode_rle_short_polygon_missing_and_empty(tmp_path: Path) -> None:
    assert SEGMENT_CLASSES == ("card", "inner_frame")

    images_dir = tmp_path / "imgs"
    # card_a лежит в корне images_dir, хотя в JSON путь с подпапкой -> проверка fallback по basename
    _write_dummy_image(images_dir / "card_a.png")
    _write_dummy_image(images_dir / "card_empty.png")

    coco = {
        "images": [
            {"id": 1, "file_name": "nested/dir/card_a.png", "width": 100, "height": 200},
            {"id": 2, "file_name": "missing.png", "width": 100, "height": 200},
            {"id": 3, "file_name": "card_empty.png", "width": 100, "height": 200},
        ],
        "categories": [
            {"id": 1, "name": "pokemon_card"},
            {"id": 2, "name": "inner border"},
        ],
        "annotations": [
            # Валидный полигон card
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [[0, 0, 100, 0, 100, 200, 0, 200]],
            },
            # Валидный полигон inner_frame с выходом за границы + невалидный < 3 точек
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "segmentation": [[-10, 20, 90, 20, 90, 220], [10, 10, 20, 20]],
            },
            # RLE маска -> пропуск
            {
                "id": 3,
                "image_id": 1,
                "category_id": 1,
                "segmentation": {"counts": [1, 2, 3], "size": [200, 100]},
            },
            # Аннотация на отсутствующем изображении
            {
                "id": 4,
                "image_id": 2,
                "category_id": 1,
                "segmentation": [[0, 0, 50, 0, 50, 50]],
            },
        ],
    }
    coco_path = tmp_path / "seg.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    # Без --include-empty
    out_no_empty = tmp_path / "out_no_empty"
    summary1 = convert_coco_dataset(
        coco_json=coco_path,
        images_dir=images_dir,
        output_dir=out_no_empty,
        task="segment",
        split="train",
        class_map={"pokemon_card": "card", "inner border": "inner_frame"},
        include_empty=False,
    )
    assert summary1.total_images == 3
    assert summary1.converted_images == 1
    assert summary1.missing_images == 1
    assert summary1.empty_images == 1
    assert summary1.annotations_written == 2
    assert summary1.skipped_rle == 1
    assert summary1.annotations_skipped == 3  # 1 короткий полигон + 1 RLE + 1 на missing.png
    assert summary1.class_counts == {"card": 1, "inner_frame": 1}
    assert not (out_no_empty / "labels" / "train" / "card_empty.txt").exists()

    seg_lines = (
        (out_no_empty / "labels" / "train" / "card_a.txt").read_text(encoding="utf-8").splitlines()
    )
    assert len(seg_lines) == 2
    assert seg_lines[0].startswith("0 0.000000 0.000000 1.000000 0.000000")
    assert seg_lines[1] == "1 0.000000 0.100000 0.900000 0.100000 0.900000 1.000000"

    # С --include-empty
    out_with_empty = tmp_path / "out_with_empty"
    summary2 = convert_coco_dataset(
        coco_json=coco_path,
        images_dir=images_dir,
        output_dir=out_with_empty,
        task="segment",
        split="train",
        class_map={"pokemon_card": "card", "inner border": "inner_frame"},
        include_empty=True,
    )
    assert summary2.converted_images == 2
    assert (out_with_empty / "images" / "train" / "card_empty.png").is_file()
    assert (out_with_empty / "labels" / "train" / "card_empty.txt").read_text(
        encoding="utf-8"
    ) == ""


def test_strict_classes_and_cli_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images_dir = tmp_path / "imgs"
    _write_dummy_image(images_dir / "img1.jpg")

    coco = {
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "unexpected_defect"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
    }
    coco_path = tmp_path / "strict.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected_defect"):
        convert_coco_dataset(
            coco_json=coco_path,
            images_dir=images_dir,
            output_dir=tmp_path / "out_err",
            task="detect",
            strict_classes=True,
        )

    exit_err = main(
        [
            "--coco-json",
            str(coco_path),
            "--images-dir",
            str(images_dir),
            "--output-dir",
            str(tmp_path / "out_err_cli"),
            "--task",
            "detect",
            "--strict-classes",
        ]
    )
    assert exit_err == 1

    # Успешный запуск через CLI с class-map
    cmap_path = tmp_path / "cmap.json"
    cmap_path.write_text(json.dumps({"unexpected_defect": "dent"}), encoding="utf-8")
    out_ok = tmp_path / "out_ok"
    report_path = tmp_path / "cli_report.jsonl"

    exit_ok = main(
        [
            "--coco-json",
            str(coco_path),
            "--images-dir",
            str(images_dir),
            "--output-dir",
            str(out_ok),
            "--task",
            "detect",
            "--split",
            "test",
            "--class-map",
            str(cmap_path),
            "--report",
            str(report_path),
        ]
    )
    assert exit_ok == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["task"] == "detect"
    assert payload["split"] == "test"
    assert payload["annotations_written"] == 1
    assert payload["class_counts"]["dent"] == 1
    assert (out_ok / "data.yaml").is_file()
    assert report_path.is_file()
