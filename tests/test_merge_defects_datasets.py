"""Офлайн-тесты для ml/data/merge_defects_datasets.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ml.data.merge_defects_datasets import (
    DEFECT_CLASS_NAMES,
    main,
    merge_defects_datasets,
    parse_yolo_label_file,
)


def _write_dummy_image(path: Path, content: bytes = b"fake-image-bytes") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _write_label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_merge_preserves_splits_negative_samples_and_no_leakage(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    syn_dir = tmp_path / "syn"
    out_dir = tmp_path / "out"

    # Реальный train: размеченный пример, негативный (без .txt) и коллизия card1.jpg
    _write_dummy_image(real_dir / "images" / "train" / "card1.jpg", b"real-train-1")
    _write_label(real_dir / "labels" / "train" / "card1.txt", "0 0.5 0.5 0.1 0.1\n")
    _write_dummy_image(real_dir / "images" / "train" / "neg_train.png", b"real-neg")

    # Реальный val и test
    _write_dummy_image(real_dir / "images" / "val" / "val1.jpg", b"real-val-1")
    _write_label(real_dir / "labels" / "val" / "val1.txt", "1 0.2 0.2 0.1 0.1\n")
    _write_dummy_image(real_dir / "images" / "test" / "test1.jpg", b"real-test-1")

    # Синтетика с таким же именем card1.jpg (коллизия должна быть решена через syn__)
    _write_dummy_image(syn_dir / "images" / "card1.jpg", b"syn-train-1")
    _write_label(syn_dir / "labels" / "card1.txt", "4 0.3 0.4 0.2 0.2\n")

    report = merge_defects_datasets(real_dir, syn_dir, out_dir)

    assert report.real_counts == {"train": 2, "val": 1, "test": 1}
    assert report.synthetic_added == 1
    assert report.skipped_invalid == 0
    assert report.errors == ()

    # Проверяем, что реальные файлы и негативные пустые .txt на месте
    assert (out_dir / "images" / "train" / "card1.jpg").read_bytes() == b"real-train-1"
    assert (out_dir / "labels" / "train" / "card1.txt").read_text(
        encoding="utf-8"
    ) == "0 0.5 0.5 0.1 0.1\n"
    assert (out_dir / "images" / "train" / "neg_train.png").is_file()
    assert (out_dir / "labels" / "train" / "neg_train.txt").read_text(encoding="utf-8") == ""

    # Синтетика попала строго только в train с префиксом syn__
    assert (out_dir / "images" / "train" / "syn__card1.jpg").read_bytes() == b"syn-train-1"
    assert (out_dir / "labels" / "train" / "syn__card1.txt").read_text(
        encoding="utf-8"
    ) == "4 0.3 0.4 0.2 0.2\n"

    assert sorted(p.name for p in (out_dir / "images" / "val").iterdir()) == ["val1.jpg"]
    assert sorted(p.name for p in (out_dir / "images" / "test").iterdir()) == ["test1.jpg"]
    assert (out_dir / "labels" / "test" / "test1.txt").read_text(encoding="utf-8") == ""

    assert report.real_train_boxes_by_class["whitening"] == 1
    assert report.synthetic_train_boxes_by_class["print_line"] == 1
    assert report.total_train_boxes_by_class["whitening"] == 1
    assert report.total_train_boxes_by_class["print_line"] == 1


@pytest.mark.parametrize(
    "structure",
    [
        ("images", "labels"),
        ("images/train", "labels/train"),
        ("train/images", "train/labels"),
    ],
)
def test_supports_synthetic_directory_layouts(tmp_path: Path, structure: tuple[str, str]) -> None:
    real_dir = tmp_path / "real"
    syn_dir = tmp_path / "syn"
    out_dir = tmp_path / "out"

    _write_dummy_image(real_dir / "images" / "train" / "r1.jpg")
    _write_label(real_dir / "labels" / "train" / "r1.txt", "0 0.5 0.5 0.1 0.1\n")

    img_sub, lbl_sub = structure
    _write_dummy_image(syn_dir / img_sub / "s1.jpg")
    _write_label(syn_dir / lbl_sub / "s1.txt", "7 0.5 0.5 0.2 0.2\n")

    report = merge_defects_datasets(real_dir, syn_dir, out_dir)
    assert report.synthetic_added == 1
    assert (out_dir / "images" / "train" / "syn__s1.jpg").is_file()
    assert (out_dir / "labels" / "train" / "syn__s1.txt").is_file()


def test_label_validation_and_skipping_invalid_samples(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    syn_dir = tmp_path / "syn"
    out_dir = tmp_path / "out"

    _write_dummy_image(real_dir / "images" / "train" / "valid_real.jpg")
    _write_label(real_dir / "labels" / "train" / "valid_real.txt", "2 0.5 0.5 0.3 0.3\n")

    # Битый реальный пример (class_id=8)
    _write_dummy_image(real_dir / "images" / "val" / "bad_class.jpg")
    _write_label(real_dir / "labels" / "val" / "bad_class.txt", "8 0.5 0.5 0.1 0.1\n")

    # Набор невалидных синтетических примеров
    bad_cases = {
        "bad_class_syn": "8 0.5 0.5 0.2 0.2\n",
        "coord_gt_1": "0 1.05 0.5 0.2 0.2\n",
        "zero_width": "0 0.5 0.5 0.0 0.2\n",
        "non_numeric": "0 abc 0.5 0.2 0.2\n",
        "empty_syn": "   \n\n",
    }
    for stem, label_text in bad_cases.items():
        _write_dummy_image(syn_dir / "images" / f"{stem}.jpg")
        _write_label(syn_dir / "labels" / f"{stem}.txt", label_text)

    # Синтетика вообще без .txt
    _write_dummy_image(syn_dir / "images" / "no_label_syn.jpg")

    # Один валидный синтетический пример
    _write_dummy_image(syn_dir / "images" / "good_syn.jpg")
    _write_label(syn_dir / "labels" / "good_syn.txt", "5 0.5 0.5 0.1 0.1\n")

    report = merge_defects_datasets(real_dir, syn_dir, out_dir)
    assert report.real_counts == {"train": 1, "val": 0, "test": 0}
    assert report.synthetic_added == 1
    assert report.skipped_invalid == 7
    assert len(report.errors) == 7
    assert (out_dir / "images" / "train" / "syn__good_syn.jpg").is_file()
    assert not (out_dir / "images" / "val" / "bad_class.jpg").exists()

    # Прямой тест parse_yolo_label_file
    bad_file = syn_dir / "labels" / "coord_gt_1.txt"
    boxes, err = parse_yolo_label_file(bad_file)
    assert boxes == []
    assert err is not None


def test_filtering_limits_and_seed_reproducibility(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    syn_dir = tmp_path / "syn"
    _write_dummy_image(real_dir / "images" / "train" / "r.jpg")
    _write_label(real_dir / "labels" / "train" / "r.txt", "0 0.5 0.5 0.1 0.1\n")

    # 4 синтетических файла с print_line (4), + один содержит еще и scratch (3)
    for idx in range(4):
        _write_dummy_image(syn_dir / "images" / f"p{idx}.jpg")
        extra = "3 0.2 0.2 0.1 0.1\n" if idx == 0 else ""
        _write_label(syn_dir / "labels" / f"p{idx}.txt", f"4 0.5 0.5 0.1 0.1\n{extra}")

    # 3 синтетических файла только с stain (7)
    for idx in range(3):
        _write_dummy_image(syn_dir / "images" / f"s{idx}.jpg")
        _write_label(syn_dir / "labels" / f"s{idx}.txt", "7 0.5 0.5 0.1 0.1\n")

    # Фильтр --classes print_line: должен взять все 4 p*, сохранив бокс scratch в p0
    out_filtered = tmp_path / "out_filtered"
    rep_filtered = merge_defects_datasets(
        real_dir,
        syn_dir,
        out_filtered,
        classes=["print_line"],
    )
    assert rep_filtered.synthetic_added == 4
    assert rep_filtered.synthetic_train_boxes_by_class["print_line"] == 4
    assert rep_filtered.synthetic_train_boxes_by_class["scratch"] == 1
    assert rep_filtered.synthetic_train_boxes_by_class["stain"] == 0

    # Лимит --max-synthetic 3 и воспроизводимость по seed
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    rep_a = merge_defects_datasets(real_dir, syn_dir, out_a, max_synthetic=3, seed=123)
    rep_b = merge_defects_datasets(real_dir, syn_dir, out_b, max_synthetic=3, seed=123)
    assert rep_a.synthetic_added == 3
    assert rep_b.synthetic_added == 3
    assert sorted(p.name for p in (out_a / "images" / "train").iterdir()) == sorted(
        p.name for p in (out_b / "images" / "train").iterdir()
    )

    # Лимит --max-synthetic-per-class 2: stain ровно 2,
    # print_line максимум 3 (т.к. p0 содержит еще и scratch, не достигший лимита)
    out_per_cls = tmp_path / "out_per_cls"
    rep_per_cls = merge_defects_datasets(
        real_dir,
        syn_dir,
        out_per_cls,
        max_synthetic_per_class=2,
        seed=42,
    )
    assert rep_per_cls.synthetic_train_boxes_by_class["stain"] == 2
    assert rep_per_cls.synthetic_train_boxes_by_class["scratch"] == 1
    assert 2 <= rep_per_cls.synthetic_train_boxes_by_class["print_line"] <= 3


def test_dataset_yaml_and_cli_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    real_dir = tmp_path / "real"
    syn_dir = tmp_path / "syn"
    out_dir = tmp_path / "out"
    report_file = tmp_path / "reports" / "merge.json"

    _write_dummy_image(real_dir / "images" / "train" / "r1.jpg")
    _write_label(real_dir / "labels" / "train" / "r1.txt", "0 0.5 0.5 0.1 0.1\n")
    _write_dummy_image(syn_dir / "images" / "s1.jpg")
    _write_label(syn_dir / "labels" / "s1.txt", "6 0.4 0.4 0.2 0.2\n")

    exit_code = main(
        [
            "--real-dir",
            str(real_dir),
            "--synthetic-dir",
            str(syn_dir),
            "--output-dir",
            str(out_dir),
            "--report",
            str(report_file),
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    stdout_data = json.loads(captured.out)
    assert stdout_data["real_counts"] == {"train": 1, "val": 0, "test": 0}
    assert stdout_data["synthetic_added"] == 1

    assert report_file.is_file()
    raw_report = report_file.read_text(encoding="utf-8")
    assert raw_report.endswith("\n")
    assert json.loads(raw_report) == stdout_data

    # Проверка dataset.yaml
    dataset_yaml = yaml.safe_load((out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert dataset_yaml["path"] == out_dir.resolve().as_posix()
    assert dataset_yaml["train"] == "images/train"
    assert dataset_yaml["val"] == "images/val"
    assert dataset_yaml["test"] == "images/test"
    assert dataset_yaml["nc"] == 8
    assert dataset_yaml["names"] == {idx: name for idx, name in enumerate(DEFECT_CLASS_NAMES)}

    # Ошибка при несуществующем пути -> код возврата 1
    assert (
        main(
            [
                "--real-dir",
                str(tmp_path / "missing"),
                "--synthetic-dir",
                str(syn_dir),
                "--output-dir",
                str(out_dir),
            ]
        )
        == 1
    )

    # Ошибка при пустом итоговом train -> код возврата 1
    empty_real = tmp_path / "empty_real"
    empty_syn = tmp_path / "empty_syn"
    (empty_real / "images" / "train").mkdir(parents=True)
    (empty_syn / "images").mkdir(parents=True)
    (empty_syn / "labels").mkdir(parents=True)
    assert (
        main(
            [
                "--real-dir",
                str(empty_real),
                "--synthetic-dir",
                str(empty_syn),
                "--output-dir",
                str(tmp_path / "out_empty"),
            ]
        )
        == 1
    )
