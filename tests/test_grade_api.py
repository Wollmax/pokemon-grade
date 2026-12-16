"""Интеграционные и юнит-тесты FastAPI-бэкенда инференса (`/health`, `/api/v1/grade`)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.app.main as main_module
import backend.app.pipeline as pipeline_module
from backend.app.db import DatabaseHealth
from backend.app.inference import (
    FallbackCardSegmenter,
    FallbackDefectDetector,
    FallbackGradeAggregator,
    check_image_quality,
)
from backend.app.model_registry import ModelRegistry, ModelRunRecord, ModelStage
from backend.app.pipeline import GradingPipeline
from backend.app.pricing import CardPrices
from ml.geometry.crops import CardCropsBundle, crop_pixel_bbox_to_normalized
from shared.contracts import (
    SCHEMA_VERSION,
    CardSide,
    DefectType,
    DetectedDefect,
    GradingResult,
    IdentifiedCard,
)


def _make_textured_card_bgr(width: int = 600, height: int = 840) -> np.ndarray:
    """Создает синтетическое резкое изображение карты без пересветов."""
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    # Внешний контур карты и внутренняя рамка с четкими гранями для Лапласиана
    cv2.rectangle(img, (25, 25), (width - 25, height - 25), (210, 190, 60), thickness=-1)
    cv2.rectangle(img, (60, 70), (width - 60, height - 70), (70, 110, 175), thickness=-1)
    for y in range(100, height - 100, 28):
        cv2.line(img, (80, y), (width - 80, y), (140, 160, 200), thickness=2)
    return img


def _encode_png(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


class _FakeEmbedder:
    def embed_image(self, image: Any) -> np.ndarray:
        _ = image
        vec = np.ones(768, dtype=np.float32)
        return vec / np.linalg.norm(vec)


class _FakePriceProvider:
    def __init__(self, prices: CardPrices | None) -> None:
        self._prices = prices

    def fetch_prices(self, card: IdentifiedCard) -> CardPrices | None:
        _ = card
        return self._prices


class _DummyConn:
    def __enter__(self) -> _DummyConn:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_check_image_quality_accepts_sharp_and_rejects_blur_or_glare() -> None:
    sharp = _make_textured_card_bgr()
    sharp_res = check_image_quality(sharp, CardSide.FRONT)
    assert sharp_res.is_acceptable is True
    assert sharp_res.rejection_reason is None
    assert sharp_res.blur_score >= 40.0

    blurry = np.full((300, 300, 3), 120, dtype=np.uint8)
    blur_res = check_image_quality(blurry, CardSide.BACK)
    assert blur_res.is_acceptable is False
    assert blur_res.rejection_reason is not None

    glare = np.full((300, 300, 3), 255, dtype=np.uint8)
    glare_res = check_image_quality(glare, CardSide.FRONT)
    assert glare_res.is_acceptable is False
    assert glare_res.glare_ratio > 0.9


def test_model_registry_caches_downloaded_artifact(tmp_path: Path) -> None:
    download_calls = 0

    class _FakeStorage:
        def download_file(self, key: str, local_path: str | Path) -> Path:
            nonlocal download_calls
            download_calls += 1
            dest = Path(local_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"onnx-dummy-bytes")
            return dest

    registry = ModelRegistry(
        cache_dir=tmp_path / "cache",
        storage_client_factory=lambda: _FakeStorage(),  # type: ignore[arg-type,return-value]
    )
    run = ModelRunRecord(
        id="run-1",
        model_stage=ModelStage.SEGMENTATION,
        version_tag="seg-v0.1",
        trained_by="lead_pc",
        artifact_s3_key="models/seg-v0.1/segmentation.onnx",
        is_production=True,
    )

    first = registry.resolve_artifact(run)
    second = registry.resolve_artifact(run)

    assert first == second
    assert first.is_file()
    assert download_calls == 1


def test_model_registry_fallback_when_db_unavailable(tmp_path: Path) -> None:
    def _failing_conn() -> Any:
        raise RuntimeError("DB offline")

    registry = ModelRegistry(cache_dir=tmp_path, connection_factory=_failing_conn)
    bundle = registry.load_active_bundle(allow_fallback_on_error=True)
    assert bundle.bundle_version == "fallback-v0"
    assert bundle.artifact_paths == {}


def test_health_endpoint_ok_and_degraded() -> None:
    pipeline = GradingPipeline(
        segmenter=FallbackCardSegmenter(),
        defect_detector=FallbackDefectDetector(),
        grade_aggregator=FallbackGradeAggregator(),
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        price_provider=_FakePriceProvider(None),
        enable_catalog_lookup=False,
    )

    ok_app = main_module.create_app(
        pipeline=pipeline,
        db_health_checker=lambda: DatabaseHealth(
            connected=True,
            pgvector_installed=True,
            existing_tables=("cards_catalog",),
            missing_tables=(),
        ),
        save_requests=False,
    )
    ok_resp = TestClient(ok_app).get("/health")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["status"] == "ok"
    assert ok_resp.json()["schema_version"] == SCHEMA_VERSION

    degraded_app = main_module.create_app(
        pipeline=pipeline,
        db_health_checker=lambda: DatabaseHealth(
            connected=False,
            pgvector_installed=False,
            existing_tables=(),
            missing_tables=("cards_catalog",),
            error="timeout",
        ),
        save_requests=False,
    )
    deg_resp = TestClient(degraded_app).get("/health")
    assert deg_resp.status_code == 200
    assert deg_resp.json()["status"] == "degraded"


def test_grade_endpoint_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_card = IdentifiedCard(
        external_id="base1-4",
        name="Charizard",
        set_name="Base Set",
        card_number="4/102",
        match_confidence=0.96,
    )
    monkeypatch.setattr(
        pipeline_module,
        "search_similar_cards",
        lambda conn, emb, top_k=1: [expected_card],
    )

    class _MockDefectDetector:
        def detect(
            self,
            scan_1500x2100: np.ndarray,
            side: CardSide,
            crops: CardCropsBundle,
        ) -> list[DetectedDefect]:
            _ = scan_1500x2100
            if side != CardSide.BACK:
                return []
            corner = crops.corners[0]
            bbox = crop_pixel_bbox_to_normalized(corner, (20.0, 20.0, 80.0, 80.0))
            return [
                DetectedDefect(
                    side=side,
                    defect_type=DefectType.WHITENING,
                    confidence=0.88,
                    severity=0.45,
                    bbox=bbox,
                )
            ]

    pipeline = GradingPipeline(
        segmenter=FallbackCardSegmenter(),
        defect_detector=_MockDefectDetector(),
        grade_aggregator=FallbackGradeAggregator(),
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        price_provider=_FakePriceProvider(
            CardPrices(raw_price_usd=100.0, psa9_price_usd=260.0, psa10_price_usd=900.0)
        ),
        connection_factory=lambda: _DummyConn(),  # type: ignore[arg-type,return-value]
        model_bundle_version="test-bundle-v1",
        enable_catalog_lookup=True,
    )
    app = main_module.create_app(pipeline=pipeline, save_requests=False)
    client = TestClient(app)

    png_front = _encode_png(_make_textured_card_bgr())
    png_back = _encode_png(_make_textured_card_bgr())

    resp = client.post(
        "/api/v1/grade",
        files={
            "front": ("front.png", png_front, "image/png"),
            "back": ("back.png", png_back, "image/png"),
        },
        data={"scale": "BGS", "is_slabbed": "true", "grading_fee_usd": "30"},
    )
    assert resp.status_code == 200
    parsed = GradingResult.model_validate(resp.json())

    assert parsed.schema_version == SCHEMA_VERSION
    assert parsed.scale == "BGS"
    assert parsed.model_bundle_version == "test-bundle-v1"
    assert parsed.identified_card == expected_card
    assert len(parsed.quality_checks) == 2
    assert all(q.is_acceptable for q in parsed.quality_checks)
    assert len(parsed.defects) == 1
    assert parsed.defects[0].side == CardSide.BACK
    assert sum(parsed.grade_probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert parsed.roi is not None
    assert parsed.roi.recommendation in {"send_to_grade", "sell_raw"}


def test_grade_endpoint_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = GradingPipeline(
        segmenter=FallbackCardSegmenter(),
        defect_detector=FallbackDefectDetector(),
        grade_aggregator=FallbackGradeAggregator(),
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        price_provider=_FakePriceProvider(None),
        enable_catalog_lookup=False,
    )
    app = main_module.create_app(pipeline=pipeline, save_requests=False)
    client = TestClient(app)
    valid_png = _encode_png(_make_textured_card_bgr())

    # 1. Пустой файл -> 400
    empty_resp = client.post(
        "/api/v1/grade",
        files={
            "front": ("front.png", b"", "image/png"),
            "back": ("back.png", valid_png, "image/png"),
        },
    )
    assert empty_resp.status_code == 400

    # 2. Битые байты -> 422
    corrupt_resp = client.post(
        "/api/v1/grade",
        files={
            "front": ("front.png", b"not-an-image", "image/png"),
            "back": ("back.png", valid_png, "image/png"),
        },
    )
    assert corrupt_resp.status_code == 422

    # 3. Превышение лимита размера -> 413
    monkeypatch.setattr(main_module, "MAX_UPLOAD_IMAGE_BYTES", 100)
    big_resp = client.post(
        "/api/v1/grade",
        files={
            "front": ("front.png", valid_png, "image/png"),
            "back": ("back.png", valid_png, "image/png"),
        },
    )
    assert big_resp.status_code == 413
