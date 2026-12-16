"""Офлайн-тесты FastAPI-эндпоинтов идентификации карт."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import api as api_mod
from backend.app import catalog as catalog_mod
from backend.app.embeddings import DINOV2_BASE_DIM, DINOv2Embedder


class _DummyDINOv2(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        feats = torch.zeros((batch_size, DINOV2_BASE_DIM), dtype=x.dtype, device=x.device)
        feats[:, 0] = 1.0
        return feats


def _make_fake_conn_factory() -> tuple[MagicMock, object]:
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False
    cur = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False
    return conn, lambda: conn


def _jpeg_bytes(color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (240, 336), color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(catalog_mod, "register_vector", lambda _conn: None)
    conn, conn_factory = _make_fake_conn_factory()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchone.return_value = (20906,)

    embedder = DINOv2Embedder(model=_DummyDINOv2(), device="cpu", use_amp=False)
    app = api_mod.create_app(
        embedder=embedder,
        connection_factory=conn_factory,  # type: ignore[arg-type]
        data_root=tmp_path / "data",
    )

    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["db_connected"] is True
    assert payload["catalog_count"] == 20906
    assert payload["device"] == "cpu"


def test_identify_card_success_and_invalid_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(catalog_mod, "register_vector", lambda _conn: None)
    conn, conn_factory = _make_fake_conn_factory()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.return_value = [
        (
            "base1-4",
            "Charizard",
            "Base Set",
            "4/102",
            0.05,
            "base1",
            "Rare Holo",
            True,
            "data/raw/cards-images/base1/charizard.jpg",
            250.0,
            600.0,
            5000.0,
        ),
        (
            "base1-2",
            "Blastoise",
            "Base Set",
            "2/102",
            0.22,
            "base1",
            "Rare Holo",
            True,
            "data/raw/cards-images/base1/blastoise.jpg",
            None,
            None,
            None,
        ),
    ]

    embedder = DINOv2Embedder(model=_DummyDINOv2(), device="cpu", use_amp=False)
    app = api_mod.create_app(
        embedder=embedder,
        connection_factory=conn_factory,  # type: ignore[arg-type]
        data_root=tmp_path / "data",
    )

    with TestClient(app) as client:
        ok_resp = client.post(
            "/api/v1/identify?top_k=2",
            files={"file": ("card.jpg", _jpeg_bytes(), "image/jpeg")},
        )
        bad_resp = client.post(
            "/api/v1/identify",
            files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
        )
        empty_resp = client.post(
            "/api/v1/identify",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )

    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert len(body["matches"]) == 2
    first = body["matches"][0]
    assert first["card"]["external_id"] == "base1-4"
    assert first["card"]["name"] == "Charizard"
    assert first["card"]["match_confidence"] == pytest.approx(0.95)
    assert first["set_code"] == "base1"
    assert first["is_holo"] is True
    assert first["image_url"] == "/api/v1/cards/base1-4/image?max_dim=480"
    assert first["price_psa10_usd"] == 5000.0
    assert body["device"] == "cpu"
    assert np.isfinite(body["blur_score"])
    assert 0.0 <= body["glare_ratio"] <= 1.0

    assert bad_resp.status_code == 400
    assert empty_resp.status_code == 400


def test_get_card_image_serves_file_and_blocks_traversal(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    img_dir = data_root / "raw" / "cards"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "charizard.jpg"
    img_file.write_bytes(_jpeg_bytes((220, 80, 20)))

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("secret", encoding="utf-8")

    conn, conn_factory = _make_fake_conn_factory()
    cur = conn.cursor.return_value.__enter__.return_value
    embedder = DINOv2Embedder(model=_DummyDINOv2(), device="cpu", use_amp=False)
    app = api_mod.create_app(
        embedder=embedder,
        connection_factory=conn_factory,  # type: ignore[arg-type]
        data_root=data_root,
    )

    with TestClient(app) as client:
        cur.fetchone.return_value = ("data/raw/cards/charizard.jpg",)
        ok_resp = client.get("/api/v1/cards/base1-4/image")
        thumb_resp = client.get("/api/v1/cards/base1-4/image?max_dim=200")

        cur.fetchone.return_value = None
        missing_resp = client.get("/api/v1/cards/unknown-1/image")

        cur.fetchone.return_value = ("../secret.txt",)
        traversal_resp = client.get("/api/v1/cards/evil-1/image")

    assert ok_resp.status_code == 200
    assert ok_resp.headers["content-type"].startswith("image/")
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(thumb_resp.content)) as thumb_img:
        assert max(thumb_img.size) <= 200
    assert missing_resp.status_code == 404
    assert traversal_resp.status_code == 403
