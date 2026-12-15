"""Офлайн юнит-тесты для DINOv2-эмбеддингов, pgvector-каталога и парсера каталога."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PIL import Image

from backend.app import catalog as catalog_mod
from backend.app.catalog import (
    CatalogCardRecord,
    distance_to_confidence,
    fetch_existing_external_ids,
    search_similar_cards,
    upsert_cards_batch,
)
from backend.app.embeddings import DINOV2_BASE_DIM, DINOv2Embedder, l2_normalize
from scripts.build_cards_catalog import (
    ParsedCard,
    _extract_image_number_tokens,
    collect_local_catalog_cards,
    embed_cards_resilient,
    index_local_image_sets,
    parse_tcgdex_card,
    parse_tcgdex_set,
    strip_ts_comments,
    verify_catalog_search,
)
from shared.contracts import IdentifiedCard


class _FakeDINOv2(torch.nn.Module):
    """Детерминированная оффлайн-заглушка для DINOv2-base."""

    def __init__(self, out_dim: int = DINOV2_BASE_DIM, return_dict: bool = False) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.return_dict = return_dict

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        batch_size = x.shape[0]
        # Детерминированные признаки из средних значений каналов + фиксированный сдвиг
        channel_means = x.mean(dim=(2, 3))  # (B, 3)
        feats = torch.zeros((batch_size, self.out_dim), dtype=x.dtype, device=x.device)
        feats[:, :3] = channel_means + 1.0
        feats[:, 3] = 2.0
        if self.return_dict:
            return {"x_norm_clstoken": feats}
        return feats


def _make_mock_conn(fetchall_rows: list[tuple[object, ...]] | None = None) -> MagicMock:
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False
    cur = MagicMock()
    cur.fetchall.return_value = fetchall_rows or []
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False
    return conn


def test_l2_normalize_1d_2d_and_zero_vectors() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(vec)
    assert normed.dtype == np.float32
    assert np.allclose(normed, [0.6, 0.8], atol=1e-6)
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-6)

    mat = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]], dtype=np.float32)
    normed_mat = l2_normalize(mat)
    assert np.allclose(normed_mat[0], [0.0, 0.0, 0.0])
    assert np.isclose(np.linalg.norm(normed_mat[1]), 1.0, atol=1e-6)


def test_dinov2_embedder_batching_shape_and_normalization(tmp_path: Path) -> None:
    img_path = tmp_path / "card.png"
    Image.new("RGB", (100, 140), color=(200, 50, 30)).save(img_path)
    pil_img = Image.new("RGB", (80, 110), color=(20, 150, 220))
    arr_img = np.full((90, 64, 3), 120, dtype=np.uint8)

    embedder = DINOv2Embedder(
        model=_FakeDINOv2(return_dict=True),
        device="cpu",
        use_amp=False,
        batch_size=2,
    )
    assert embedder.embed_images([]).shape == (0, DINOV2_BASE_DIM)

    embs = embedder.embed_images([img_path, pil_img, arr_img])
    assert embs.shape == (3, DINOV2_BASE_DIM)
    assert embs.dtype == np.float32
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, np.ones(3, dtype=np.float32), atol=1e-5)

    single = embedder.embed_image(pil_img)
    assert single.shape == (DINOV2_BASE_DIM,)
    assert np.allclose(single, embs[1], atol=1e-6)


def test_dinov2_embedder_validation_errors() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        DINOv2Embedder(model=_FakeDINOv2(), device="cpu", batch_size=0)
    with pytest.raises(ValueError, match="image_size"):
        DINOv2Embedder(model=_FakeDINOv2(), device="cpu", image_size=225)

    bad_dim_embedder = DINOv2Embedder(model=_FakeDINOv2(out_dim=384), device="cpu")
    with pytest.raises(ValueError, match="768"):
        bad_dim_embedder.embed_image(Image.new("RGB", (64, 64)))


def test_distance_to_confidence_and_record_validation() -> None:
    assert distance_to_confidence(0.0) == 1.0
    assert distance_to_confidence(0.25) == pytest.approx(0.75)
    assert distance_to_confidence(1.0) == 0.0
    assert distance_to_confidence(1.4) == 0.0
    assert distance_to_confidence(-0.2) == 1.0
    assert distance_to_confidence(float("nan")) == 0.0

    raw_vec = np.ones(DINOV2_BASE_DIM, dtype=np.float32) * 3.0
    rec = CatalogCardRecord(
        external_id="base1-4",
        name="Charizard",
        set_code="base1",
        set_name="Base Set",
        card_number="4/102",
        reference_url="data/raw/cards-images/base-set/charizard.jpg",
        embedding=raw_vec,
    )
    assert rec.embedding is not None
    assert np.isclose(np.linalg.norm(rec.embedding), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="768"):
        CatalogCardRecord(
            external_id="base1-4",
            name="Charizard",
            set_code="base1",
            set_name="Base Set",
            card_number="4/102",
            reference_url="ref.jpg",
            embedding=np.ones(128, dtype=np.float32),
        )


def test_upsert_cards_batch_and_fetch_existing(monkeypatch: pytest.MonkeyPatch) -> None:
    register_calls: list[object] = []
    monkeypatch.setattr(catalog_mod, "register_vector", lambda conn: register_calls.append(conn))

    conn = _make_mock_conn(fetchall_rows=[("base1-4",), ("base1-2",)])
    vec = np.ones(DINOV2_BASE_DIM, dtype=np.float32)
    records = [
        CatalogCardRecord(
            external_id=f"base1-{idx}",
            name=f"Card {idx}",
            set_code="base1",
            set_name="Base Set",
            card_number=f"{idx}/102",
            reference_url=f"cards/{idx}.jpg",
            embedding=vec,
        )
        for idx in (1, 2, 3)
    ]

    written = upsert_cards_batch(conn, records, batch_size=2, register=True)
    assert written == 3
    assert register_calls == [conn]
    cur = conn.cursor.return_value.__enter__.return_value
    assert cur.execute.call_count == 2
    assert conn.commit.call_count == 2
    sql_used = cur.execute.call_args_list[0].args[0]
    assert "ON CONFLICT (external_id) DO UPDATE" in sql_used
    assert cur.execute.call_args_list[0].args[0].count("%s::vector") == 2
    assert cur.execute.call_args_list[1].args[0].count("%s::vector") == 1

    existing = fetch_existing_external_ids(conn, external_ids=["base1-4", "base1-2"])
    assert existing == {"base1-4", "base1-2"}
    assert fetch_existing_external_ids(conn, external_ids=[]) == set()


def test_upsert_cards_batch_recovers_on_operational_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    monkeypatch.setattr(catalog_mod, "register_vector", lambda _conn: None)
    failing_conn = _make_mock_conn()
    failing_cur = failing_conn.cursor.return_value.__enter__.return_value
    failing_cur.execute.side_effect = psycopg.OperationalError("connection closed")

    fresh_conns: list[MagicMock] = []

    def make_fresh_conn() -> MagicMock:
        fresh = _make_mock_conn()
        fresh_conns.append(fresh)
        return fresh

    vec = np.ones(DINOV2_BASE_DIM, dtype=np.float32)
    records = [
        CatalogCardRecord(
            external_id=f"base1-{idx}",
            name=f"Card {idx}",
            set_code="base1",
            set_name="Base Set",
            card_number=f"{idx}/102",
            reference_url=f"cards/{idx}.jpg",
            embedding=vec,
        )
        for idx in (1, 2, 3)
    ]

    written = upsert_cards_batch(
        failing_conn,
        records,
        batch_size=3,
        register=True,
        connection_factory=make_fresh_conn,
        fallback_subchunk_size=1,
    )
    assert written == 3
    assert len(fresh_conns) == 3
    for fc in fresh_conns:
        assert fc.commit.call_count == 1


def test_search_similar_cards_maps_identified_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog_mod, "register_vector", lambda _conn: None)
    conn = _make_mock_conn(
        fetchall_rows=[
            ("base1-4", "Charizard", "Base Set", "4/102", 0.08),
            ("base1-2", "Blastoise", "Base Set", "2/102", 0.35),
        ]
    )

    query = np.ones(DINOV2_BASE_DIM, dtype=np.float32)
    hits = search_similar_cards(
        conn,
        query,
        top_k=2,
        language="en",
        set_code="base1",
        register=True,
        ef_search=64,
    )

    assert len(hits) == 2
    assert isinstance(hits[0], IdentifiedCard)
    assert hits[0].external_id == "base1-4"
    assert hits[0].match_confidence == pytest.approx(0.92)
    assert hits[1].match_confidence == pytest.approx(0.65)

    cur = conn.cursor.return_value.__enter__.return_value
    assert cur.execute.call_count == 2
    assert "SET LOCAL hnsw.ef_search = 64" in cur.execute.call_args_list[0].args[0]
    search_sql, search_params = cur.execute.call_args_list[1].args
    assert "<=>" in search_sql
    assert "WITH query_vec AS" in search_sql
    assert "language = %s" in search_sql
    assert "set_code = %s" in search_sql
    assert len(search_params) == 4
    assert search_params[-1] == 2

    with pytest.raises(ValueError, match="top_k"):
        search_similar_cards(conn, query, top_k=0, register=False)


def test_ts_parser_and_local_image_matching(tmp_path: Path) -> None:
    tcg_dir = tmp_path / "tcgdex" / "data"
    serie_dir = tcg_dir / "Base"
    set_dir = serie_dir / "Base Set"
    set_dir.mkdir(parents=True)

    set_ts = serie_dir / "Base Set.ts"
    set_ts.write_text(
        """
        import { Set } from '../../interfaces'
        const base1: Set = {
            id: "base1",
            name: {
                en: "Base Set",
                // "fake": comment with quotes
                fr: "Set de Base"
            },
            tcgOnline: "BS",
            cardCount: { official: 102 },
            abbreviations: { official: "BS" }
        }
        export default base1
        """,
        encoding="utf-8",
    )

    (set_dir / "4.ts").write_text(
        """
        const card = {
            name: { en: "Charizard" },
            rarity: "Rare",
            variants: [{ type: "holo" }]
        }
        export default card
        """,
        encoding="utf-8",
    )
    (set_dir / "43.ts").write_text(
        """
        const card = {
            name: { en: "Abra" },
            rarity: "Common",
            variants: { normal: true, holo: false }
        }
        export default card
        """,
        encoding="utf-8",
    )

    img_set_dir = tmp_path / "cards-images" / "Pokemon TCG" / "base-set"
    img_set_dir.mkdir(parents=True)
    Image.new("RGB", (60, 84), color=(255, 100, 0)).save(
        img_set_dir / "charizard-base-set-bs-4.jpg"
    )
    Image.new("RGB", (60, 84), color=(180, 120, 220)).save(img_set_dir / "abra-base-set-bs-43.jpg")

    cleaned = strip_ts_comments('const a = "// keep"; // drop\n/* drop */ const b = "ok";')
    assert "// keep" in cleaned
    assert "// drop" not in cleaned

    parsed_set = parse_tcgdex_set(set_ts)
    assert parsed_set.set_code == "base1"
    assert parsed_set.official_count == 102

    charizard = parse_tcgdex_card(set_dir / "4.ts", parsed_set)
    assert charizard is not None
    assert charizard.external_id == "base1-4"
    assert charizard.card_number == "4/102"
    assert charizard.is_holo is True

    cards, report = collect_local_catalog_cards(
        tcgdex_dir=tcg_dir,
        images_dir=tmp_path / "cards-images",
        set_filter={"base1"},
    )
    assert report["cards_matched"] == 2
    by_id = {c.external_id: c for c in cards}
    assert by_id["base1-4"].image_path is not None
    assert by_id["base1-4"].image_path.name == "charizard-base-set-bs-4.jpg"
    assert by_id["base1-43"].is_holo is False

    # Проверка verify_catalog_search с моком БД
    conn = _make_mock_conn()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.side_effect = [
        [("base1-4", "Charizard", "Base Set", "4/102", 0.05)],
        [("base1-4", "Charizard", "Base Set", "4/102", 0.05)],
    ]
    embedder = DINOv2Embedder(model=_FakeDINOv2(), device="cpu", batch_size=2)
    metrics = verify_catalog_search(
        conn=conn,
        embedder=embedder,
        cards=[by_id["base1-4"]],
        sample_size=1,
        seed=42,
    )
    assert metrics.sample_size == 1
    assert metrics.top1_accuracy == 1.0
    assert metrics.top3_accuracy == 1.0


def test_upsert_cards_batch_retries_and_halves_subchunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    monkeypatch.setattr(catalog_mod, "register_vector", lambda _conn: None)
    failing_conn = _make_mock_conn()
    failing_conn.cursor.return_value.__enter__.return_value.execute.side_effect = (
        psycopg.InterfaceError("closed")
    )

    attempts = 0

    def make_flaky_conn() -> MagicMock:
        nonlocal attempts
        attempts += 1
        conn = _make_mock_conn()
        cur = conn.cursor.return_value.__enter__.return_value

        def execute_side_effect(sql: str, params: list[object]) -> None:
            # 2-строчные вставки всегда падают (имитация statement_timeout),
            # а одиночные вставки падают только на самой первой попытке
            if sql.count("%s::vector") > 1 or attempts == 4:
                raise psycopg.OperationalError("timeout")

        cur.execute.side_effect = execute_side_effect
        return conn

    vec = np.ones(DINOV2_BASE_DIM, dtype=np.float32)
    records = [
        CatalogCardRecord(
            external_id=f"base1-{idx}",
            name=f"Card {idx}",
            set_code="base1",
            set_name="Base Set",
            card_number=f"{idx}/102",
            reference_url=f"cards/{idx}.jpg",
            embedding=vec,
        )
        for idx in (1, 2)
    ]

    written = upsert_cards_batch(
        failing_conn,
        records,
        batch_size=2,
        register=False,
        connection_factory=make_flaky_conn,
        fallback_subchunk_size=2,
        max_retries=2,
        retry_backoff_sec=0.0,
    )
    assert written == 2
    assert attempts >= 4


def test_embed_cards_resilient_skips_corrupt_images(tmp_path: Path) -> None:
    valid_path = tmp_path / "good.jpg"
    corrupt_path = tmp_path / "bad.jpg"
    Image.new("RGB", (60, 84), color=(20, 120, 200)).save(valid_path)
    corrupt_path.write_bytes(b"not-an-image")

    cards = [
        ParsedCard(
            external_id="base1-1",
            local_id="1",
            name="Alakazam",
            set_code="base1",
            set_name="Base Set",
            card_number="1/102",
            language="en",
            rarity="Rare",
            is_holo=True,
            image_path=valid_path,
            reference_url="good.jpg",
        ),
        ParsedCard(
            external_id="base1-2",
            local_id="2",
            name="Blastoise",
            set_code="base1",
            set_name="Base Set",
            card_number="2/102",
            language="en",
            rarity="Rare",
            is_holo=True,
            image_path=corrupt_path,
            reference_url="bad.jpg",
        ),
    ]

    embedder = DINOv2Embedder(model=_FakeDINOv2(), device="cpu", batch_size=2)
    valid_cards, vectors, skipped = embed_cards_resilient(embedder, cards, batch_size=2)
    assert [c.external_id for c in valid_cards] == ["base1-1"]
    assert vectors.shape == (1, DINOV2_BASE_DIM)
    assert len(skipped) == 1
    assert skipped[0][0] == "base1-2"

    # Ошибка размерности модели не должна маскироваться под битое изображение
    bad_dim_embedder = DINOv2Embedder(model=_FakeDINOv2(out_dim=384), device="cpu", batch_size=2)
    with pytest.raises(ValueError, match="768"):
        embed_cards_resilient(bad_dim_embedder, [cards[0]], batch_size=2)


def test_verify_catalog_search_handles_corrupt_and_reconnects(tmp_path: Path) -> None:
    import psycopg

    good_path = tmp_path / "good.jpg"
    bad_path = tmp_path / "bad.jpg"
    Image.new("RGB", (60, 84), color=(40, 200, 90)).save(good_path)
    bad_path.write_bytes(b"corrupt")

    cards = [
        ParsedCard(
            external_id="base1-1",
            local_id="1",
            name="Alakazam",
            set_code="base1",
            set_name="Base Set",
            card_number="1/102",
            language="en",
            rarity="Rare",
            is_holo=True,
            image_path=good_path,
        ),
        ParsedCard(
            external_id="base1-2",
            local_id="2",
            name="Blastoise",
            set_code="base1",
            set_name="Base Set",
            card_number="2/102",
            language="en",
            rarity="Rare",
            is_holo=True,
            image_path=bad_path,
        ),
    ]

    failing_conn = _make_mock_conn()
    failing_conn.cursor.return_value.__enter__.return_value.execute.side_effect = (
        psycopg.OperationalError("pooler reset")
    )
    recovered_conn = _make_mock_conn(
        fetchall_rows=[("base1-1", "Alakazam", "Base Set", "1/102", 0.04)]
    )

    embedder = DINOv2Embedder(model=_FakeDINOv2(), device="cpu", batch_size=2)
    metrics = verify_catalog_search(
        conn=failing_conn,
        embedder=embedder,
        cards=cards,
        sample_size=1,
        seed=42,
        connection_factory=lambda: recovered_conn,
    )
    assert metrics.sample_size == 1
    assert metrics.top1_hits == 1
    assert metrics.top3_hits == 1
    assert recovered_conn.__exit__.call_count == 1


def test_upsert_cards_batch_prefer_fresh_connections_parallel() -> None:
    fresh_conns: list[MagicMock] = []

    def make_fresh_conn() -> MagicMock:
        conn = _make_mock_conn()
        fresh_conns.append(conn)
        return conn

    vec = np.ones(DINOV2_BASE_DIM, dtype=np.float32)
    records = [
        CatalogCardRecord(
            external_id=f"base1-{idx}",
            name=f"Card {idx}",
            set_code="base1",
            set_name="Base Set",
            card_number=f"{idx}/102",
            reference_url=f"cards/{idx}.jpg",
            embedding=vec,
        )
        for idx in range(5)
    ]

    written = upsert_cards_batch(
        None,
        records,
        batch_size=10,
        register=False,
        connection_factory=make_fresh_conn,
        fallback_subchunk_size=2,
        prefer_fresh_connections=True,
        max_workers=2,
    )
    assert written == 5
    assert len(fresh_conns) == 3


def test_extract_image_number_tokens_and_subset_aliases(tmp_path: Path) -> None:
    assert _extract_image_number_tokens("sv1_en_001-1") == ["001"]
    assert _extract_image_number_tokens("sv2_en_045") == ["045"]
    assert _extract_image_number_tokens("svbsp_en_005") == ["005"]
    assert _extract_image_number_tokens("h01-ampharos-expedition") == ["h01"]
    assert _extract_image_number_tokens("30th-Anniversary-Card-List-10-Common") == ["10"]
    assert _extract_image_number_tokens("unown-unseen-forces-uf-a") == ["a"]

    tcg_dir = tmp_path / "tcgdex" / "data"
    serie_dir = tcg_dir / "Sword & Shield"
    parent_cards = serie_dir / "Shining Fates"
    subset_cards = serie_dir / "Shining Fates Shiny Vault"
    parent_cards.mkdir(parents=True)
    subset_cards.mkdir(parents=True)

    (serie_dir / "Shining Fates.ts").write_text(
        'const s = { id: "swsh4.5", name: { en: "Shining Fates" }, cardCount: { official: 72 } }\n',
        encoding="utf-8",
    )
    (serie_dir / "Shining Fates Shiny Vault.ts").write_text(
        'const s = { id: "swsh4.5sv", name: { en: "Shining Fates Shiny Vault" }, '
        "cardCount: { official: 122 } }\n",
        encoding="utf-8",
    )

    img_dir = tmp_path / "cards-images" / "Pokemon TCG" / "shining-fates"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (60, 84)).save(img_dir / "en_US-SF-SV001-rowlet.jpg")

    from scripts.build_cards_catalog import discover_local_sets

    parsed_sets = discover_local_sets(tcg_dir)
    matched_dirs = index_local_image_sets(tmp_path / "cards-images", parsed_sets)
    assert matched_dirs["swsh4.5"] == img_dir
    assert matched_dirs["swsh4.5sv"] == img_dir
