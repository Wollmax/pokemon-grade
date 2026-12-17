"""Офлайн-тесты для ml/data/prepare_inner_frame_dataset.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from ml.data.prepare_inner_frame_dataset import (
    CLASS_NAMES,
    load_class_mapping,
    main,
    parse_and_validate_label,
    polygon_area,
    prepare_inner_frame_dataset,
)


def _make_png(
    path: Path,
    color: tuple[int, int, int] = (120, 180, 220),
    size: tuple[int, int] = (64, 64),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")


def _rect_poly(x1: float, y1: float, x2: float, y2: float) -> str:
    return f"{x1} {y1} {x2} {y1} {x2} {y2} {x1} {y2}"


def test_polygon_area_cases() -> None:
    # Квадрат 0.5 x 0.5
    assert polygon_area([(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]) == pytest.approx(0.25)
    # Прямоугольник 0.8 x 0.4
    assert polygon_area([(0.1, 0.2), (0.9, 0.2), (0.9, 0.6), (0.1, 0.6)]) == pytest.approx(0.32)
    # Вырожденные полигоны
    assert polygon_area([(0.0, 0.0), (1.0, 1.0)]) == 0.0
    assert polygon_area([(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]) == pytest.approx(0.0)


def test_load_class_mapping_list_and_dict_and_missing(tmp_path: Path) -> None:
    # Отсутствует data.yaml -> канонический маппинг
    assert load_class_mapping(tmp_path) == {0: 0, 1: 1}

    # Список с перестановкой классов и неизвестным классом
    (tmp_path / "data.yaml").write_text(
        yaml.safe_dump({"names": ["inner-frame", "Pokemon Card", "background"]}),
        encoding="utf-8",
    )
    assert load_class_mapping(tmp_path) == {0: 1, 1: 0}

    # Словарь с алиасами
    (tmp_path / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "outer_card", 1: "artwork_frame", 2: "noise"}}),
        encoding="utf-8",
    )
    assert load_class_mapping(tmp_path) == {0: 0, 1: 1}


def test_parse_and_validate_label_invariants(tmp_path: Path) -> None:
    mapping = {0: 0, 1: 1}

    # 1. Валидная пара: card [0.1..0.9] (area=0.64), inner_frame [0.15..0.85] (ratio=0.7656)
    valid_lbl = tmp_path / "valid.txt"
    valid_lbl.write_text(
        f"0 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n1 {_rect_poly(0.15, 0.15, 0.85, 0.85)}\n",
        encoding="utf-8",
    )
    lines, err = parse_and_validate_label(valid_lbl, mapping)
    assert err is None
    assert lines is not None and len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("1 ")

    # 2. Перепутанные классы (inner_frame больше card -> area_ratio > 0.96)
    swapped_lbl = tmp_path / "swapped.txt"
    swapped_lbl.write_text(
        f"1 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n0 {_rect_poly(0.15, 0.15, 0.85, 0.85)}\n",
        encoding="utf-8",
    )
    lines, err = parse_and_validate_label(swapped_lbl, mapping)
    assert lines is None and err == "inner_frame_outside_card"

    # Почти равные (внутри, но area_ratio > 0.96)
    too_large_lbl = tmp_path / "too_large.txt"
    too_large_lbl.write_text(
        f"0 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n1 {_rect_poly(0.105, 0.105, 0.895, 0.895)}\n",
        encoding="utf-8",
    )
    lines, err = parse_and_validate_label(too_large_lbl, mapping)
    assert lines is None and err == "inner_frame_area_too_large"

    # 3. Слишком мелкая рамка (area_ratio < 0.50)
    small_lbl = tmp_path / "small.txt"
    small_lbl.write_text(
        f"0 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n1 {_rect_poly(0.3, 0.3, 0.6, 0.6)}\n",
        encoding="utf-8",
    )
    lines, err = parse_and_validate_label(small_lbl, mapping)
    assert lines is None and err == "inner_frame_area_too_small"

    # 4. Выход inner_frame за пределы card больше containment_eps=0.01
    outside_lbl = tmp_path / "outside.txt"
    outside_lbl.write_text(
        f"0 {_rect_poly(0.2, 0.2, 0.8, 0.8)}\n1 {_rect_poly(0.15, 0.22, 0.75, 0.78)}\n",
        encoding="utf-8",
    )
    lines, err = parse_and_validate_label(outside_lbl, mapping)
    assert lines is None and err == "inner_frame_outside_card"

    # 5. Отсутствие inner_frame: отказ по умолчанию и успех при allow_card_only=True
    card_only_lbl = tmp_path / "card_only.txt"
    card_only_lbl.write_text(f"0 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n", encoding="utf-8")
    lines, err = parse_and_validate_label(card_only_lbl, mapping, allow_card_only=False)
    assert lines is None and err == "missing_inner_frame"

    lines, err = parse_and_validate_label(card_only_lbl, mapping, allow_card_only=True)
    assert err is None and lines is not None and len(lines) == 1

    # 6. Координаты вне [0.0, 1.0]
    oob_lbl = tmp_path / "oob.txt"
    oob_lbl.write_text(
        f"0 {_rect_poly(-0.02, 0.1, 0.9, 0.9)}\n1 {_rect_poly(0.15, 0.15, 0.85, 0.85)}\n",
        encoding="utf-8",
    )
    lines, err = parse_and_validate_label(oob_lbl, mapping)
    assert lines is None and err == "coordinates_out_of_bounds"

    # 7. Меньше 3 вершин
    few_pts_lbl = tmp_path / "few_pts.txt"
    few_pts_lbl.write_text("0 0.1 0.1 0.9 0.9\n", encoding="utf-8")
    lines, err = parse_and_validate_label(few_pts_lbl, mapping)
    assert lines is None and err == "invalid_polygon_vertices"


def test_dedup_priority_test_over_train_and_corrupted_image(tmp_path: Path) -> None:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"

    # Перевёрнутые классы в data.yaml: 0 -> inner_frame, 1 -> card
    (in_dir / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (in_dir / "data.yaml").write_text(
        yaml.safe_dump({"names": ["inner_frame", "card"]}),
        encoding="utf-8",
    )

    # Дубликат в train и test (одинаковое содержимое -> одинаковый SHA-256)
    _make_png(in_dir / "images" / "train" / "dup.png", color=(10, 20, 30))
    _make_png(in_dir / "images" / "test" / "dup_copy.png", color=(10, 20, 30))
    lbl_text = f"1 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n0 {_rect_poly(0.15, 0.15, 0.85, 0.85)}\n"
    (in_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (in_dir / "labels" / "test").mkdir(parents=True, exist_ok=True)
    (in_dir / "labels" / "train" / "dup.txt").write_text(lbl_text, encoding="utf-8")
    (in_dir / "labels" / "test" / "dup_copy.txt").write_text(lbl_text, encoding="utf-8")

    # Уникальный сэмпл в train
    _make_png(in_dir / "images" / "train" / "uniq.png", color=(200, 50, 50))
    (in_dir / "labels" / "train" / "uniq.txt").write_text(lbl_text, encoding="utf-8")

    # Битое изображение в val
    (in_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (in_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (in_dir / "images" / "val" / "broken.png").write_bytes(b"not-a-png")
    (in_dir / "labels" / "val" / "broken.txt").write_text(lbl_text, encoding="utf-8")

    report = prepare_inner_frame_dataset(in_dir, out_dir)
    assert report.total_scanned == 4
    assert report.corrupted_images == 1
    assert report.duplicates_removed == 1
    assert report.split_counts == {"train": 1, "val": 0, "test": 1}
    assert report.both_classes_count == 2
    assert report.card_only_count == 0

    # Дубликат остался именно в test
    assert (out_dir / "images" / "test" / "dup_copy.png").is_file()
    assert not (out_dir / "images" / "train" / "dup.png").exists()

    # Проверяем data.yaml
    data_yaml = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["nc"] == 2
    assert data_yaml["names"] == {0: CLASS_NAMES[0], 1: CLASS_NAMES[1]}
    assert data_yaml["train"] == "images/train"
    assert data_yaml["val"] == "images/val"
    assert data_yaml["test"] == "images/test"


def test_flat_input_deterministic_split_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    in_dir = tmp_path / "flat_in"
    out_dir_1 = tmp_path / "flat_out_1"
    out_dir_2 = tmp_path / "flat_out_2"
    report_path = tmp_path / "reports" / "summary.json"

    lbl_text = f"0 {_rect_poly(0.1, 0.1, 0.9, 0.9)}\n1 {_rect_poly(0.15, 0.15, 0.85, 0.85)}\n"
    (in_dir / "labels").mkdir(parents=True, exist_ok=True)
    for idx in range(10):
        _make_png(in_dir / "images" / f"card_{idx:02d}.png", color=(idx * 20, 100, 150))
        (in_dir / "labels" / f"card_{idx:02d}.txt").write_text(lbl_text, encoding="utf-8")

    exit_code = main(
        [
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir_1),
            "--val-ratio",
            "0.2",
            "--test-ratio",
            "0.1",
            "--seed",
            "123",
            "--report",
            str(report_path),
        ]
    )
    assert exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["split_counts"] == {"train": 7, "val": 2, "test": 1}
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == stdout_payload

    # Повторный запуск с тем же seed даёт точно такое же распределение файлов
    rep2 = prepare_inner_frame_dataset(in_dir, out_dir_2, val_ratio=0.2, test_ratio=0.1, seed=123)
    assert rep2.split_counts == {"train": 7, "val": 2, "test": 1}
    for split in ("train", "val", "test"):
        files1 = sorted(p.name for p in (out_dir_1 / "images" / split).iterdir())
        files2 = sorted(p.name for p in (out_dir_2 / "images" / split).iterdir())
        assert files1 == files2


def test_cli_returns_1_when_train_empty(tmp_path: Path) -> None:
    in_dir = tmp_path / "empty_in"
    out_dir = tmp_path / "empty_out"
    (in_dir / "images").mkdir(parents=True, exist_ok=True)
    (in_dir / "labels").mkdir(parents=True, exist_ok=True)

    exit_code = main(["--input-dir", str(in_dir), "--output-dir", str(out_dir)])
    assert exit_code == 1
