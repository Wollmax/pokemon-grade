"""Тесты генератора синтетических дефектов с YOLO-разметкой."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.data.synthetic_defects import (
    DEFAULT_CLASS_NAMES,
    DEFECT_NAME_TO_ID,
    SyntheticDefect,
    SyntheticReport,
    bbox_to_yolo_line,
    draw_corner_wear,
    draw_crease,
    draw_edge_wear,
    draw_print_line,
    draw_stain,
    generate_dataset,
    main,
    render_defect,
)


def test_class_ids_match_detector_order() -> None:
    """ID классов совпадают с порядком классов детектора."""
    assert [DEFECT_NAME_TO_ID[n] for n in DEFAULT_CLASS_NAMES] == [0, 1, 2, 3, 4, 5, 6, 7]


def test_bbox_to_yolo_line() -> None:
    """Рамка переводится в нормированную YOLO-строку с шестью знаками."""
    box = SyntheticDefect(1, 10, 20, 30, 60)
    assert bbox_to_yolo_line(1, box, 100, 100) == ("1 0.200000 0.400000 0.200000 0.400000")


@pytest.mark.parametrize("class_name", DEFAULT_CLASS_NAMES)
def test_each_defect_changes_image_and_returns_bbox(class_name: str) -> None:
    """Каждый дефект меняет изображение и возвращает корректную рамку."""
    image = np.full((256, 256, 3), 128, dtype=np.uint8)
    before = image.copy()
    rng = np.random.default_rng(seed=0)

    defect = render_defect(image, class_name, rng)

    assert defect.class_id == DEFECT_NAME_TO_ID[class_name]
    assert 0 <= defect.x1 < defect.x2 <= 256
    assert 0 <= defect.y1 < defect.y2 <= 256
    assert not np.array_equal(image, before)


def test_corner_wear_touches_a_corner() -> None:
    """Износ угла всегда прилегает к одному из четырех углов."""
    for seed in range(20):
        image = np.full((256, 256, 3), 128, dtype=np.uint8)
        rng = np.random.default_rng(seed=seed)
        defect = draw_corner_wear(image, rng)
        assert min(defect.x1, 256 - defect.x2) == 0
        assert min(defect.y1, 256 - defect.y2) == 0


def test_edge_wear_touches_an_edge() -> None:
    """Износ края всегда прилегает хотя бы к одной стороне изображения."""
    for seed in range(20):
        image = np.full((256, 256, 3), 128, dtype=np.uint8)
        rng = np.random.default_rng(seed=seed)
        defect = draw_edge_wear(image, rng)
        assert (
            min(
                defect.x1,
                256 - defect.x2,
                defect.y1,
                256 - defect.y2,
            )
            == 0
        )


def test_new_drawers_are_deterministic_and_valid() -> None:
    """print_line, crease и stain детерминированы и возвращают валидную рамку."""
    drawers = (
        ("print_line", draw_print_line, 4),
        ("crease", draw_crease, 6),
        ("stain", draw_stain, 7),
    )
    for class_name, drawer, expected_id in drawers:
        for seed in range(10):
            image_a = np.full((256, 256, 3), 128, dtype=np.uint8)
            image_b = np.full((256, 256, 3), 128, dtype=np.uint8)
            before = image_a.copy()

            defect_a = drawer(image_a, np.random.default_rng(seed=seed))
            defect_b = drawer(image_b, np.random.default_rng(seed=seed))

            assert defect_a == defect_b
            assert np.array_equal(image_a, image_b)
            assert not np.array_equal(image_a, before)
            assert defect_a.class_id == expected_id == DEFECT_NAME_TO_ID[class_name]
            assert 0 <= defect_a.x1 < defect_a.x2 <= 256
            assert 0 <= defect_a.y1 < defect_a.y2 <= 256


def _make_clean_dir(tmp_path: Path) -> Path:
    """Создает временную папку с чистыми, битыми и посторонними файлами."""
    clean = tmp_path / "clean"
    clean.mkdir()
    image_a = np.full((128, 128, 3), 120, dtype=np.uint8)
    image_b = np.full((128, 128, 3), 180, dtype=np.uint8)
    cv2.imencode(".png", image_a)[1].tofile(clean / "чистый.png")
    cv2.imencode(".png", image_b)[1].tofile(clean / "second.png")
    (clean / "broken.jpg").write_bytes(b"not an image")
    (clean / "notes.txt").write_text("ignore me", encoding="utf-8")
    return clean


def test_generate_dataset_writes_images_labels_and_report(tmp_path: Path) -> None:
    """Генерация пишет images/labels/report и корректно учитывает ошибки."""
    clean = _make_clean_dir(tmp_path)
    out = tmp_path / "out"

    report = generate_dataset(clean, out, copies_per_image=2, seed=7)

    assert report.total == 3
    assert report.generated == 4
    assert report.failed == 1
    assert set(report.boxes_by_class) == set(DEFAULT_CLASS_NAMES)
    assert sum(report.boxes_by_class.values()) >= 4
    assert report == SyntheticReport(
        total=3,
        generated=4,
        failed=1,
        boxes_by_class=report.boxes_by_class,
    )

    images = sorted((out / "train" / "images").glob("*.jpg"))
    labels = sorted((out / "train" / "labels").glob("*.txt"))
    assert len(images) == 4
    assert len(labels) == 4
    assert [p.stem for p in images] == [p.stem for p in labels]
    assert not (out / "val").exists()
    assert not (out / "test").exists()

    for label_path in labels:
        lines = label_path.read_text(encoding="utf-8").splitlines()
        assert lines
        for line in lines:
            parts = line.split()
            assert len(parts) == 5
            class_id = int(parts[0])
            assert class_id in {0, 1, 2, 3, 4, 5, 6, 7}
            for value in parts[1:]:
                numeric = float(value)
                assert 0.0 <= numeric <= 1.0

    report_lines = (out / "synthetic_report.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(report_lines) == 5
    records = [json.loads(line) for line in report_lines]
    assert sum(1 for rec in records if "error" in rec) == 1


def test_generate_dataset_is_deterministic(tmp_path: Path) -> None:
    """Одинаковый seed дает одинаковую разметку и одинаковый отчет."""
    clean = tmp_path / "clean"
    clean.mkdir()
    rng = np.random.default_rng(seed=1)
    for name in ("a.png", "b.png"):
        image = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        cv2.imencode(".png", image)[1].tofile(clean / name)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    report_a = generate_dataset(clean, out_a, copies_per_image=2, seed=42)
    report_b = generate_dataset(clean, out_b, copies_per_image=2, seed=42)

    assert report_a == report_b
    labels_a = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((out_a / "train" / "labels").glob("*.txt"))
    }
    labels_b = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((out_b / "train" / "labels").glob("*.txt"))
    }
    assert labels_a == labels_b


def test_cli_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI обрабатывает существующую папку и возвращает 1 для несуществующей."""
    clean = _make_clean_dir(tmp_path)
    out = tmp_path / "cli_out"

    exit_code = main(["--input-dir", str(clean), "--output-dir", str(out)])
    assert exit_code == 0

    captured = capsys.readouterr()
    assert "total=" in captured.out

    missing_code = main(["--input-dir", str(tmp_path / "missing"), "--output-dir", str(out)])
    assert missing_code == 1


def test_cli_runs_only_new_defect_classes(tmp_path: Path) -> None:
    """CLI с --classes print_line crease stain пишет только классы 4, 6 и 7."""
    clean = _make_clean_dir(tmp_path)
    out = tmp_path / "cli_new_classes_out"

    exit_code = main(
        [
            "--input-dir",
            str(clean),
            "--output-dir",
            str(out),
            "--classes",
            "print_line",
            "crease",
            "stain",
            "--copies",
            "3",
            "--seed",
            "5",
        ]
    )
    assert exit_code == 0

    labels = sorted((out / "train" / "labels").glob("*.txt"))
    assert labels
    seen: set[int] = set()
    for label_path in labels:
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            assert len(parts) == 5
            class_id = int(parts[0])
            assert class_id in {4, 6, 7}
            seen.add(class_id)
    assert seen

    report_lines = (out / "synthetic_report.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in report_lines]
    generated = [rec for rec in records if "error" not in rec]
    assert generated
    for rec in generated:
        for defect in rec["defects"]:
            assert defect["class_id"] in {4, 6, 7}
            assert defect["class_name"] in {"print_line", "crease", "stain"}
