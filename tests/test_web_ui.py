"""Тесты раздачи веб-интерфейса съемки карт, статики, CORS и совместимости с API."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.app.main as main_module
from backend.app.db import DatabaseHealth
from backend.app.inference import (
    FallbackCardSegmenter,
    FallbackDefectDetector,
    FallbackGradeAggregator,
)
from backend.app.pipeline import GradingPipeline
from shared.contracts import SCHEMA_VERSION, GradingResult


class _FakeEmbedder:
    def embed_image(self, image: Any) -> np.ndarray:
        _ = image
        vec = np.ones(768, dtype=np.float32)
        return vec / np.linalg.norm(vec)


class _FakePriceProvider:
    def fetch_prices(self, card: Any) -> None:
        _ = card
        return None


def _build_test_pipeline() -> GradingPipeline:
    return GradingPipeline(
        segmenter=FallbackCardSegmenter(),
        defect_detector=FallbackDefectDetector(),
        grade_aggregator=FallbackGradeAggregator(),
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        price_provider=_FakePriceProvider(),
        enable_catalog_lookup=False,
    )


def _make_card_png_bytes() -> bytes:
    img = np.full((840, 600, 3), 35, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (570, 810), (200, 180, 70), thickness=-1)
    cv2.rectangle(img, (70, 80), (530, 760), (65, 110, 170), thickness=-1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_web_ui_index_and_static_assets() -> None:
    app = main_module.create_app(
        pipeline=_build_test_pipeline(),
        db_health_checker=lambda: DatabaseHealth(
            connected=True,
            pgvector_installed=True,
            existing_tables=("cards_catalog",),
            missing_tables=(),
        ),
        save_requests=False,
    )
    client = TestClient(app)

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]
    html = index_resp.text

    for expected_fragment in (
        'href="/static/styles.css"',
        'src="/static/app.js"',
        'id="camera-video"',
        'id="front-file-input"',
        'id="back-file-input"',
        'id="grade-form"',
        'name="scale"',
        'value="PSA"',
        'value="BGS"',
        'value="CGC"',
        'name="is_slabbed"',
        'name="grading_fee_usd"',
        'id="report-section"',
        'id="identified-card-box"',
        'id="predicted-grade-box"',
        'id="grade-probabilities-box"',
        'id="subgrades-box"',
        'id="centering-box"',
        'id="defects-box"',
        'id="roi-box"',
        'id="report-disclaimer"',
    ):
        assert expected_fragment in html

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers["content-type"]
    assert "aspect-ratio: 63 / 88" in css_resp.text
    assert "color-scheme: dark" in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers["content-type"]
    assert "/api/v1/grade" in js_resp.text
    assert "/health" in js_resp.text
    assert "analyzeImageData" in js_resp.text
    assert "getUserMedia" in js_resp.text
    assert "environment" in js_resp.text


def test_web_ui_does_not_break_health_or_grade_endpoints() -> None:
    app = main_module.create_app(
        pipeline=_build_test_pipeline(),
        db_health_checker=lambda: DatabaseHealth(
            connected=True,
            pgvector_installed=True,
            existing_tables=("cards_catalog",),
            missing_tables=(),
        ),
        save_requests=False,
    )
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["schema_version"] == SCHEMA_VERSION

    card_png = _make_card_png_bytes()
    grade_resp = client.post(
        "/api/v1/grade",
        files={
            "front": ("front.png", card_png, "image/png"),
            "back": ("back.png", card_png, "image/png"),
        },
        data={"scale": "PSA", "is_slabbed": "false", "grading_fee_usd": "25"},
    )
    assert grade_resp.status_code == 200
    parsed = GradingResult.model_validate(grade_resp.json())
    assert parsed.scale == "PSA"
    assert len(parsed.quality_checks) == 2


def test_cors_middleware_controlled_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    app_no_cors = main_module.create_app(
        pipeline=_build_test_pipeline(),
        db_health_checker=lambda: DatabaseHealth(
            connected=True,
            pgvector_installed=True,
            existing_tables=("cards_catalog",),
            missing_tables=(),
        ),
        save_requests=False,
    )
    resp_no_cors = TestClient(app_no_cors).get(
        "/health",
        headers={"Origin": "https://studio.example"},
    )
    assert resp_no_cors.status_code == 200
    assert "access-control-allow-origin" not in resp_no_cors.headers

    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://studio.example, http://localhost:3000")
    app_with_cors = main_module.create_app(
        pipeline=_build_test_pipeline(),
        db_health_checker=lambda: DatabaseHealth(
            connected=True,
            pgvector_installed=True,
            existing_tables=("cards_catalog",),
            missing_tables=(),
        ),
        save_requests=False,
    )
    resp_with_cors = TestClient(app_with_cors).get(
        "/health",
        headers={"Origin": "https://studio.example"},
    )
    assert resp_with_cors.status_code == 200
    assert resp_with_cors.headers.get("access-control-allow-origin") == "https://studio.example"
