"""Единые Pydantic-контракты (shared/contracts.py).

Жесткий договор между ML-пайплайном (Worker Agent / DeepSeek)
и бэкендом/фронтендом (Lead Agent / Antigravity).
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


SCHEMA_VERSION = "1.0.0"


class CardSide(str, Enum):
    FRONT = "front"
    BACK = "back"


class GradingScale(str, Enum):
    PSA = "PSA"
    BGS = "BGS"
    CGC = "CGC"


class DefectType(str, Enum):
    WHITENING = "whitening"
    CORNER_WEAR = "corner_wear"
    EDGE_WEAR = "edge_wear"
    SCRATCH = "scratch"
    PRINT_LINE = "print_line"
    DENT = "dent"
    CREASE = "crease"
    STAIN = "stain"


class NormalizedBBox(BaseModel):
    """Нормализованные координаты [0.0, 1.0] относительно выровненного скана 1500x2100."""

    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_order(self) -> "NormalizedBBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("x2 должен быть больше x1, а y2 больше y1")
        return self


class ImageQualityCheck(BaseModel):
    """Результат проверки качества входного фото/кадра до инференса."""

    side: CardSide
    is_acceptable: bool
    blur_score: float = Field(..., description="Дисперсия Лапласиана (выше = резче)")
    glare_ratio: float = Field(..., ge=0.0, le=1.0, description="Доля пересвеченных пикселей")
    rejection_reason: Optional[str] = None


class CenteringMetrics(BaseModel):
    """Геометрический расчет центровки по рамке (в процентах, сумма по оси = 100)."""

    side: CardSide
    left_pct: float = Field(..., ge=0.0, le=100.0)
    right_pct: float = Field(..., ge=0.0, le=100.0)
    top_pct: float = Field(..., ge=0.0, le=100.0)
    bottom_pct: float = Field(..., ge=0.0, le=100.0)
    score_10: float = Field(..., ge=1.0, le=10.0)


class DetectedDefect(BaseModel):
    """Один дефект, найденный детектором на выровненном скане."""

    side: CardSide
    defect_type: DefectType
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: float = Field(..., ge=0.0, le=1.0, description="Оценка серьезности дефекта")
    bbox: NormalizedBBox


class SubGrades(BaseModel):
    """Четыре классических субгрейда по 10-балльной шкале."""

    centering: float = Field(..., ge=1.0, le=10.0)
    corners: float = Field(..., ge=1.0, le=10.0)
    edges: float = Field(..., ge=1.0, le=10.0)
    surface: float = Field(..., ge=1.0, le=10.0)


class IdentifiedCard(BaseModel):
    """Результат векторного поиска карты в PostgreSQL (pgvector)."""

    external_id: str
    name: str
    set_name: str
    card_number: str
    match_confidence: float = Field(..., ge=0.0, le=1.0)


class GradingROI(BaseModel):
    """Экономика грейдинга (ожидаемая выгода отправки карты)."""

    raw_price_usd: Optional[float] = None
    psa9_price_usd: Optional[float] = None
    psa10_price_usd: Optional[float] = None
    grading_fee_usd: float = Field(default=25.0, ge=0.0)
    expected_value_usd: Optional[float] = None
    recommendation: str = Field(
        ...,
        description="Например: 'send_to_grade', 'sell_raw', 'insufficient_price_data'",
    )


class GradingResult(BaseModel):
    """Итоговый контракт ответа ML-пайплайна для бэкенда и клиента."""

    schema_version: str = SCHEMA_VERSION
    scale: GradingScale = GradingScale.PSA
    identified_card: Optional[IdentifiedCard] = None
    quality_checks: List[ImageQualityCheck]
    centering_front: CenteringMetrics
    centering_back: CenteringMetrics
    subgrades: SubGrades
    defects: List[DetectedDefect] = Field(default_factory=list)
    predicted_grade: float = Field(..., ge=1.0, le=10.0)
    grade_probabilities: Dict[str, float] = Field(
        ...,
        description="Распределение вероятностей по грейдам, например {'10': 0.28, '9': 0.62, '8': 0.10}",
    )
    roi: Optional[GradingROI] = None
    model_bundle_version: str
    disclaimer: str = (
        "Предварительная оценка ИИ (pre-grading). Не гарантирует итоговый балл PSA/BGS/CGC."
    )