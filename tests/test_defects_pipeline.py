"""Юнит-тесты подготовки кроп-датасета дефектов, конфига и letterbox/unletterbox детектора."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

from backend.app.inference import (
    DEFECT_CLASS_ORDER,
    OnnxDefectDetector,
    SegmentationOutput,
    _default_ort_providers,
)
from ml.data.prepare_defects_dataset import (
    CandidateDefectSample,
    SourceDefectBox,
    load_source_class_mapping,
    parse_and_remap_defect_label,
    prepare_defects_dataset,
    validate_no_split_leakage,
)
from ml.geometry.crops import (
    DEFAULT_EDGE_SEGMENT_LENGTH,
    CropKind,
    CropRegion,
    generate_all_crops,
)
from ml.train.train_defects import load_train_config
from shared.contracts import CardSide, DefectType, NormalizedBBox


def _make_card_bgr(
    width: int = 300, height: int = 420, color: tuple[int, int, int] = (80, 120, 180)
) -> np.ndarray:
    img = np.full((height, width, 3), 25, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), color, thickness=-1)
    return img


def _write_bgr_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, format="PNG")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _FullCardMockSegmenter:
    """Мок-сегментатор, возвращающий маску карты внутри границ [20:-20, 20:-20]."""

    def segment(self, image: np.ndarray) -> SegmentationOutput:
        h, w = image.shape[:2]
        card_mask = np.zeros((h, w), dtype=np.uint8)
        card_mask[20 : h - 20, 20 : w - 20] = 255
        inner_mask = np.zeros((h, w), dtype=np.uint8)
        inner_mask[35 : h - 35, 35 : w - 35] = 255
        return SegmentationOutput(
            card_mask=card_mask,
            inner_mask=inner_mask,
            backend_name="mock-seg",
        )


def test_parse_and_remap_filters_card_and_supports_polygons(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    _write_text(
        ds_dir / "data.yaml",
        "nc: 4\nnames: ['Card', 'Corner Wear', 'Edge Wear', 'Scratch']\n",
    )
    mapping = load_source_class_mapping(ds_dir)
    assert mapping == {1: 1, 2: 2, 3: 3}

    lbl = tmp_path / "sample.txt"
    _write_text(
        lbl,
        "\n".join(
            [
                "0 0.5 0.5 0.9 0.9",  # Card -> должен отфильтроваться
                "1 0.12 0.12 0.08 0.08",  # Corner Wear -> 1
                "2 0.08 0.50 0.05 0.30",  # Edge Wear -> 2
                "3 0.40 0.40 0.50 0.40 0.50 0.50 0.40 0.50",  # полигон Scratch -> 3
            ]
        )
        + "\n",
    )
    boxes = parse_and_remap_defect_label(lbl, mapping)
    assert boxes is not None
    assert [b.class_id for b in boxes] == [1, 2, 3]
    assert boxes[2].x1 == pytest.approx(0.40)
    assert boxes[2].x2 == pytest.approx(0.50)


def test_validate_no_split_leakage_raises_on_cross_split_hash() -> None:
    sample_a = CandidateDefectSample(
        dataset_name="ds1",
        split="train",
        image_path=Path("a.png"),
        image_hash="deadbeef",
        boxes=(SourceDefectBox(1, 0.1, 0.1, 0.2, 0.2),),
    )
    sample_b = CandidateDefectSample(
        dataset_name="ds2",
        split="test",
        image_path=Path("b.png"),
        image_hash="deadbeef",
        boxes=(SourceDefectBox(1, 0.1, 0.1, 0.2, 0.2),),
    )
    with pytest.raises(ValueError, match="утечка"):
        validate_no_split_leakage([sample_a, sample_b])


def test_prepare_defects_dataset_deduplicates_crops_and_builds_8_classes(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "defects_yolo"
    ds1 = raw_root / "ds_one"
    ds2 = raw_root / "ds_two"

    for ds in (ds1, ds2):
        _write_text(
            ds / "data.yaml",
            "nc: 4\nnames: ['Card', 'Corner Wear', 'Edge Wear', 'Scratch']\n",
        )

    # Уникальный train с 2 дефектами (левый верхний угол + центр поверхности)
    _write_bgr_png(
        ds1 / "train" / "images" / "train_only.png", _make_card_bgr(color=(60, 120, 200))
    )
    _write_text(
        ds1 / "train" / "labels" / "train_only.txt",
        "0 0.5 0.5 0.86 0.90\n1 0.12 0.12 0.08 0.08\n3 0.50 0.50 0.12 0.12\n",
    )

    # Одинаковый файл в train (ds1) и test (ds2) -> должен остаться только в test!
    shared_img = _make_card_bgr(color=(180, 90, 60))
    _write_bgr_png(ds1 / "train" / "images" / "dup.png", shared_img)
    _write_text(
        ds1 / "train" / "labels" / "dup.txt",
        "0 0.5 0.5 0.86 0.90\n2 0.12 0.50 0.05 0.25\n",
    )
    _write_bgr_png(ds2 / "test" / "images" / "dup_copy.png", shared_img)
    _write_text(
        ds2 / "test" / "labels" / "dup_copy.txt",
        "0 0.5 0.5 0.86 0.90\n2 0.12 0.50 0.05 0.25\n",
    )

    # Уникальный valid
    _write_bgr_png(ds2 / "valid" / "images" / "val_only.png", _make_card_bgr(color=(90, 180, 90)))
    _write_text(
        ds2 / "valid" / "labels" / "val_only.txt",
        "0 0.5 0.5 0.86 0.90\n1 0.88 0.88 0.08 0.08\n",
    )

    stats = prepare_defects_dataset(
        raw_root=raw_root,
        output_dir=out_dir,
        datasets=["ds_one", "ds_two"],
        segmenter=_FullCardMockSegmenter(),
        negative_ratio=0.25,
    )

    assert stats.duplicates_removed == 1
    assert stats.unique_images == {"train": 1, "val": 1, "test": 1}
    assert stats.positive_crops["train"] >= 2
    assert stats.negative_crops["train"] >= 1
    assert stats.positive_crops["test"] >= 1

    data_cfg = yaml.safe_load(stats.data_yaml_path.read_text(encoding="utf-8"))
    assert data_cfg["nc"] == 8
    assert data_cfg["names"] == [dt.value for dt in DEFECT_CLASS_ORDER]

    summary = json.loads(stats.summary_json_path.read_text(encoding="utf-8"))
    assert summary["class_schema_nc"] == 8
    assert summary["edge_segment_length"] == 640
    assert set(summary["active_classes_v01"]) == {"corner_wear", "edge_wear", "scratch"}

    # Проверяем, что полосы краёв нарезаны сегментами 640x256 / 256x640, а не 1500x256
    edge_imgs = list((out_dir / "test" / "images").glob("*_edge_*.jpg"))
    assert edge_imgs
    for edge_img in edge_imgs:
        with Image.open(edge_img) as im:
            assert max(im.size) == 640 and min(im.size) == 256

    # Проверяем, что в кропах нет класса 0 (Card)
    for lbl_file in out_dir.rglob("*.txt"):
        for line in lbl_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls_id = int(line.split()[0])
            assert cls_id in {1, 2, 3}


def test_load_defects_yaml_config() -> None:
    cfg = load_train_config(Path("ml/configs/defects_yolo11m.yaml"))
    assert cfg["model"] == "yolo11m.pt"
    assert cfg["amp"] is True
    assert cfg["workers"] == 0
    assert cfg["imgsz"] == 640
    assert cfg["batch"] in (4, 8)


class _FakeMeta:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _CallbackOrtSession:
    def __init__(self, fn: Any, input_shape: list[Any] | None = None) -> None:
        self._fn = fn
        self._input_shape = input_shape or [1, 3, 640, 640]

    def get_inputs(self) -> list[_FakeMeta]:
        return [_FakeMeta("images", self._input_shape)]

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[np.ndarray]:
        _ = output_names
        blob = next(iter(input_feed.values()))
        return [self._fn(blob)]


def test_onnx_defect_detector_letterbox_unletterbox_on_edge_strips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _predict_single(blob: np.ndarray) -> np.ndarray:
        assert blob.shape == (1, 3, 640, 640)
        # Выход формата (1, 4+8, 1) = (1, 12, 1)
        out = np.zeros((1, 12, 1), dtype=np.float32)
        # Предсказываем бокс в центре letterbox-холста (320, 320), размер 64x64
        out[0, 0, 0] = 320.0
        out[0, 1, 0] = 320.0
        out[0, 2, 0] = 64.0
        out[0, 3, 0] = 64.0
        # Класс 2 (edge_wear) с высокой уверенностью
        out[0, 4 + 2, 0] = 0.90
        return out

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        lambda *args, **kwargs: _CallbackOrtSession(_predict_single),
    )

    detector = OnnxDefectDetector("dummy_defects.onnx", conf_threshold=0.25)
    scan = np.zeros((2100, 1500, 3), dtype=np.uint8)
    bundle = generate_all_crops(scan)

    # Полоса верхнего края: 1500 x 256 -> при letterbox до 640x640 scale=640/1500, top_pad=265
    edge_top = bundle.get("edge_top")
    blob_top, meta_top = detector._preprocess_crop_letterbox(edge_top.image)
    assert meta_top.orig_w == 1500
    assert meta_top.orig_h == 256
    assert meta_top.new_w == 640
    assert meta_top.top > 200

    det_top = detector._parse_detections(
        _predict_single(blob_top), edge_top, CardSide.FRONT, letterbox=meta_top
    )
    assert len(det_top) == 1
    d_top = det_top[0]
    assert d_top.defect_type == DefectType.EDGE_WEAR
    # Центр по X ~ 0.5, центр по Y ~ (128 / 2100) ~ 0.061
    assert ((d_top.bbox.x1 + d_top.bbox.x2) / 2.0) == pytest.approx(0.5, abs=0.01)
    assert ((d_top.bbox.y1 + d_top.bbox.y2) / 2.0) == pytest.approx(128.0 / 2100.0, abs=0.01)

    # Полоса левого края: 256 x 2100 -> scale=640/2100, left_pad=281
    edge_left = bundle.get("edge_left")
    blob_left, meta_left = detector._preprocess_crop_letterbox(edge_left.image)
    assert meta_left.orig_w == 256
    assert meta_left.orig_h == 2100
    assert meta_left.new_h == 640
    assert meta_left.left > 250

    det_left = detector._parse_detections(
        _predict_single(blob_left), edge_left, CardSide.FRONT, letterbox=meta_left
    )
    assert len(det_left) == 1
    d_left = det_left[0]
    assert ((d_left.bbox.x1 + d_left.bbox.x2) / 2.0) == pytest.approx(128.0 / 1500.0, abs=0.01)
    assert ((d_left.bbox.y1 + d_left.bbox.y2) / 2.0) == pytest.approx(0.5, abs=0.01)


def test_onnx_defect_detector_cross_crop_nms_and_legacy_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Два перекрывающихся кропа возвращают один и тот же дефект в [0.0, 1.0] -> NMS оставит 1
    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        lambda *args, **kwargs: _CallbackOrtSession(
            lambda _blob: np.zeros((1, 12, 0), dtype=np.float32)
        ),
    )
    detector = OnnxDefectDetector("dummy.onnx", conf_threshold=0.25, nms_iou_threshold=0.45)

    crop_a = CropRegion(
        kind=CropKind.SURFACE,
        name="surface_r0_c0",
        image=np.zeros((640, 640, 3), dtype=np.uint8),
        bbox_px=(0, 0, 640, 640),
        bbox_norm=NormalizedBBox(x1=0.0, y1=0.0, x2=640 / 1500, y2=640 / 2100),
    )
    # Формат (N, 6) без letterbox (обратная совместимость)
    legacy_raw = np.array([[100.0, 100.0, 200.0, 200.0, 0.85, 3.0]], dtype=np.float32)
    parsed = detector._parse_detections(legacy_raw, crop_a, CardSide.BACK)
    assert len(parsed) == 1
    assert parsed[0].defect_type == DefectType.SCRATCH
    assert parsed[0].bbox.x1 == pytest.approx(100.0 / 1500.0, abs=1e-4)
    assert parsed[0].bbox.y1 == pytest.approx(100.0 / 2100.0, abs=1e-4)

    # Проверяем detect + cross-crop NMS на перекрывающихся кропах
    scan = np.zeros((2100, 1500, 3), dtype=np.uint8)
    bundle = generate_all_crops(scan)

    # corner_tl (0..512, 0..512) и surface_r0_c0 (0..640, 0..640) пересекаются
    def _mock_detect_for_overlap(blob: np.ndarray) -> np.ndarray:
        _ = blob
        out = np.zeros((1, 12, 1), dtype=np.float32)
        out[0, 0, 0] = 200.0
        out[0, 1, 0] = 200.0
        out[0, 2, 0] = 80.0
        out[0, 3, 0] = 80.0
        out[0, 4 + 1, 0] = 0.80
        return out

    detector.session = _CallbackOrtSession(_mock_detect_for_overlap)  # type: ignore[assignment]
    # Для corner_tl (512x512) и edge_top/left тоже, но проверяем, что дубликаты склеены NMS
    defects = detector.detect(scan, CardSide.FRONT, bundle)
    assert len(defects) < len(bundle.all_crops)
    assert all(d.defect_type == DefectType.CORNER_WEAR for d in defects)


def test_onnx_defect_detector_batches_crops_when_dynamic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_batch_sizes: list[int] = []

    def _predict_batch(blob: np.ndarray) -> np.ndarray:
        assert blob.ndim == 4 and blob.shape[1:] == (3, 640, 640)
        bsz = int(blob.shape[0])
        seen_batch_sizes.append(bsz)
        out = np.zeros((bsz, 12, 1), dtype=np.float32)
        for i in range(bsz):
            out[i, 0, 0] = 320.0
            out[i, 1, 0] = 320.0
            out[i, 2, 0] = 64.0
            out[i, 3, 0] = 64.0
            out[i, 4 + 2, 0] = 0.85
        return out

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        lambda *args, **kwargs: _CallbackOrtSession(
            _predict_batch,
            input_shape=["batch", 3, 640, 640],
        ),
    )

    detector = OnnxDefectDetector("dynamic_defects.onnx", batch_size=8, conf_threshold=0.25)
    assert detector.supports_dynamic_batch is True

    scan = np.zeros((2100, 1500, 3), dtype=np.uint8)
    bundle = generate_all_crops(scan, edge_segment_length=DEFAULT_EDGE_SEGMENT_LENGTH)
    assert len(bundle.all_crops) == 35

    defects = detector.detect(scan, CardSide.FRONT, bundle)
    assert seen_batch_sizes == [8, 8, 8, 8, 3]
    assert defects
    assert all(d.defect_type == DefectType.EDGE_WEAR for d in defects)


def test_onnx_defect_detector_falls_back_to_single_for_static_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_batch_sizes: list[int] = []

    def _predict_single(blob: np.ndarray) -> np.ndarray:
        seen_batch_sizes.append(int(blob.shape[0]))
        return np.zeros((1, 12, 0), dtype=np.float32)

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        lambda *args, **kwargs: _CallbackOrtSession(
            _predict_single,
            input_shape=[1, 3, 640, 640],
        ),
    )

    detector = OnnxDefectDetector("static_defects.onnx", batch_size=8)
    assert detector.supports_dynamic_batch is False

    scan = np.zeros((2100, 1500, 3), dtype=np.uint8)
    bundle = generate_all_crops(scan, edge_segment_length=DEFAULT_EDGE_SEGMENT_LENGTH)
    assert detector.detect(scan, CardSide.BACK, bundle) == []
    assert seen_batch_sizes == [1] * len(bundle.all_crops)


def test_default_ort_providers_prefers_cuda_and_dml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backend.app.inference._preload_gpu_dlls", lambda: None)
    monkeypatch.setattr(
        "backend.app.inference.ort.get_available_providers",
        lambda: ["CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"],
    )
    assert _default_ort_providers() == [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.setattr(
        "backend.app.inference.ort.get_available_providers",
        lambda: ["AzureExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert _default_ort_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]
