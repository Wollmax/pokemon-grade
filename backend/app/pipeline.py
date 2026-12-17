"""Оркестратор сквозного инференса PokeGrader AI (`grade_card -> GradingResult`)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import psycopg
from numpy.typing import NDArray

from backend.app.catalog import search_similar_cards
from backend.app.db import get_db_connection
from backend.app.embeddings import DINOv2Embedder
from backend.app.inference import (
    CardSegmenter,
    DefectDetector,
    GradeAggregator,
    build_defect_detector,
    build_grade_aggregator,
    build_segmenter,
    check_image_quality,
)
from backend.app.model_registry import FALLBACK_BUNDLE_VERSION, ModelRegistry, ModelStage
from backend.app.pricing import CompositePriceProvider, PriceProvider, calculate_grading_roi
from ml.geometry.centering import compute_centering
from ml.geometry.crops import DEFAULT_EDGE_SEGMENT_LENGTH, generate_all_crops
from ml.geometry.homography import CANONICAL_HEIGHT, CANONICAL_WIDTH, GeometryError, rectify_card
from shared.contracts import (
    CardSide,
    CenteringMetrics,
    GradingResult,
    GradingScale,
    IdentifiedCard,
)

logger = logging.getLogger(__name__)


def _default_canonical_inner_mask() -> NDArray[np.uint8]:
    mask = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.uint8)
    x1 = int(round(CANONICAL_WIDTH * 0.06))
    x2 = int(round(CANONICAL_WIDTH * 0.94))
    y1 = int(round(CANONICAL_HEIGHT * 0.055))
    y2 = int(round(CANONICAL_HEIGHT * 0.945))
    mask[y1:y2, x1:x2] = 255
    return mask


def _safe_compute_centering(
    warped_inner_mask: NDArray[np.uint8] | None,
    side: CardSide,
    scale: GradingScale,
) -> CenteringMetrics:
    if warped_inner_mask is not None:
        try:
            return compute_centering(warped_inner_mask, side=side, scale=scale)
        except GeometryError as exc:
            logger.warning("Фоллбек центровки для %s из-за некорректной маски: %s", side.value, exc)
    return compute_centering(_default_canonical_inner_mask(), side=side, scale=scale)


class GradingPipeline:
    """Сквозной пайплайн оценки карты по двум фото (лицо + оборот)."""

    def __init__(
        self,
        *,
        segmenter: CardSegmenter,
        defect_detector: DefectDetector,
        grade_aggregator: GradeAggregator,
        embedder: DINOv2Embedder | None = None,
        price_provider: PriceProvider | None = None,
        connection_factory: Callable[[], psycopg.Connection[Any]] = get_db_connection,
        model_bundle_version: str = FALLBACK_BUNDLE_VERSION,
        enable_catalog_lookup: bool = True,
        dinov2_lock: threading.Lock | None = None,
    ) -> None:
        self.segmenter = segmenter
        self.defect_detector = defect_detector
        self.grade_aggregator = grade_aggregator
        self.embedder = embedder or DINOv2Embedder()
        self.price_provider = price_provider or CompositePriceProvider()
        self.connection_factory = connection_factory
        self.model_bundle_version = model_bundle_version
        self.enable_catalog_lookup = enable_catalog_lookup
        self.dinov2_lock = dinov2_lock or threading.Lock()

    @classmethod
    def from_registry(
        cls,
        registry: ModelRegistry | None = None,
        *,
        connection_factory: Callable[[], psycopg.Connection[Any]] = get_db_connection,
        enable_catalog_lookup: bool = True,
    ) -> GradingPipeline:
        """Создает пайплайн, загружая активные веса из `ModelRegistry` (или фоллбеки)."""
        reg = registry or ModelRegistry(connection_factory=connection_factory)
        bundle = reg.load_active_bundle(allow_fallback_on_error=True)
        return cls(
            segmenter=build_segmenter(bundle.get_path(ModelStage.SEGMENTATION)),
            defect_detector=build_defect_detector(bundle.get_path(ModelStage.DEFECT_DETECTOR)),
            grade_aggregator=build_grade_aggregator(bundle.get_path(ModelStage.GRADE_AGGREGATOR)),
            embedder=DINOv2Embedder(),
            price_provider=CompositePriceProvider(),
            connection_factory=connection_factory,
            model_bundle_version=bundle.bundle_version,
            enable_catalog_lookup=enable_catalog_lookup,
        )

    def _identify_card(self, front_scan_bgr: NDArray[np.uint8]) -> IdentifiedCard | None:
        if not self.enable_catalog_lookup:
            return None
        try:
            front_rgb = cv2.cvtColor(front_scan_bgr, cv2.COLOR_BGR2RGB)
            with self.dinov2_lock:
                embedding = self.embedder.embed_image(front_rgb)
        except Exception as exc:
            logger.warning("Ошибка извлечения эмбеддинга DINOv2: %s", exc)
            return None

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                with self.connection_factory() as conn:
                    matches = search_similar_cards(conn, embedding, top_k=1)
                return matches[0] if matches else None
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.2)
            except Exception as exc:
                logger.warning("Ошибка поиска карты в cards_catalog: %s", exc)
                return None

        logger.warning("БД недоступна при идентификации карты: %s", last_exc)
        return None

    def grade_card(
        self,
        front_image: NDArray[np.uint8],
        back_image: NDArray[np.uint8],
        *,
        scale: GradingScale = GradingScale.PSA,
        is_slabbed: bool = False,
        grading_fee_usd: float = 25.0,
    ) -> GradingResult:
        """Выполняет полный цикл оценки карты и возвращает валидированный `GradingResult`."""
        quality_front = check_image_quality(front_image, CardSide.FRONT)
        quality_back = check_image_quality(back_image, CardSide.BACK)

        seg_front = self.segmenter.segment(front_image)
        seg_back = self.segmenter.segment(back_image)

        rect_front = rectify_card(
            front_image,
            card_mask=seg_front.card_mask,
            inner_mask=seg_front.inner_mask,
            is_slabbed=is_slabbed,
        )
        rect_back = rectify_card(
            back_image,
            card_mask=seg_back.card_mask,
            inner_mask=seg_back.inner_mask,
            is_slabbed=is_slabbed,
        )

        centering_front = _safe_compute_centering(
            rect_front.warped_inner_mask,
            CardSide.FRONT,
            scale,
        )
        centering_back = _safe_compute_centering(
            rect_back.warped_inner_mask,
            CardSide.BACK,
            scale,
        )

        identified_card = self._identify_card(rect_front.warped_image)

        front_crops = generate_all_crops(
            rect_front.warped_image,
            edge_segment_length=DEFAULT_EDGE_SEGMENT_LENGTH,
        )
        back_crops = generate_all_crops(
            rect_back.warped_image,
            edge_segment_length=DEFAULT_EDGE_SEGMENT_LENGTH,
        )
        defects = [
            *self.defect_detector.detect(rect_front.warped_image, CardSide.FRONT, front_crops),
            *self.defect_detector.detect(rect_back.warped_image, CardSide.BACK, back_crops),
        ]

        agg = self.grade_aggregator.aggregate(centering_front, centering_back, defects, scale)
        prices = self.price_provider.fetch_prices(identified_card) if identified_card else None
        roi = calculate_grading_roi(
            prices,
            agg.grade_probabilities,
            grading_fee_usd=grading_fee_usd,
        )

        return GradingResult(
            scale=scale,
            identified_card=identified_card,
            quality_checks=[quality_front, quality_back],
            centering_front=centering_front,
            centering_back=centering_back,
            subgrades=agg.subgrades,
            defects=defects,
            predicted_grade=agg.predicted_grade,
            grade_probabilities=agg.grade_probabilities,
            roi=roi,
            model_bundle_version=self.model_bundle_version,
        )


def grade_card(
    front_image: NDArray[np.uint8],
    back_image: NDArray[np.uint8],
    *,
    pipeline: GradingPipeline | None = None,
    scale: GradingScale = GradingScale.PSA,
    is_slabbed: bool = False,
    grading_fee_usd: float = 25.0,
) -> GradingResult:
    """Удобная функция-обертка для запуска сквозного инференса."""
    active_pipeline = pipeline or GradingPipeline.from_registry()
    return active_pipeline.grade_card(
        front_image,
        back_image,
        scale=scale,
        is_slabbed=is_slabbed,
        grading_fee_usd=grading_fee_usd,
    )
