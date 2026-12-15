"""Юнит-тесты валидации Pydantic-схем из shared/contracts.py."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from shared.contracts import (
    SCHEMA_VERSION,
    CardSide,
    CenteringMetrics,
    DefectType,
    DetectedDefect,
    GradingResult,
    GradingROI,
    GradingScale,
    IdentifiedCard,
    ImageQualityCheck,
    NormalizedBBox,
    SubGrades,
)


def _sample_grading_result() -> GradingResult:
    return GradingResult(
        identified_card=IdentifiedCard(
            external_id="base1-4",
            name="Charizard",
            set_name="Base Set",
            card_number="4/102",
            match_confidence=0.98,
        ),
        quality_checks=[
            ImageQualityCheck(
                side=CardSide.FRONT,
                is_acceptable=True,
                blur_score=185.4,
                glare_ratio=0.02,
            ),
            ImageQualityCheck(
                side=CardSide.BACK,
                is_acceptable=True,
                blur_score=172.0,
                glare_ratio=0.01,
            ),
        ],
        centering_front=CenteringMetrics(
            side=CardSide.FRONT,
            left_pct=49.0,
            right_pct=51.0,
            top_pct=50.5,
            bottom_pct=49.5,
            score_10=10.0,
        ),
        centering_back=CenteringMetrics(
            side=CardSide.BACK,
            left_pct=46.0,
            right_pct=54.0,
            top_pct=48.0,
            bottom_pct=52.0,
            score_10=9.5,
        ),
        subgrades=SubGrades(
            centering=9.5,
            corners=9.0,
            edges=9.5,
            surface=9.0,
        ),
        defects=[
            DetectedDefect(
                side=CardSide.BACK,
                defect_type=DefectType.WHITENING,
                confidence=0.91,
                severity=0.25,
                bbox=NormalizedBBox(x1=0.01, y1=0.02, x2=0.06, y2=0.08),
            )
        ],
        predicted_grade=9.0,
        grade_probabilities={"10": 0.15, "9": 0.75, "8": 0.10},
        roi=GradingROI(
            raw_price_usd=210.0,
            psa9_price_usd=450.0,
            psa10_price_usd=2800.0,
            grading_fee_usd=25.0,
            expected_value_usd=527.5,
            recommendation="send_to_grade",
        ),
        model_bundle_version="v0.1.0-mvp",
    )


def test_schema_version_constant() -> None:
    assert SCHEMA_VERSION == "1.0.0"


def test_normalized_bbox_valid_and_invalid_bounds() -> None:
    bbox = NormalizedBBox(x1=0.1, y1=0.2, x2=0.9, y2=0.8)
    assert bbox.x1 == 0.1
    assert bbox.y2 == 0.8

    with pytest.raises(ValidationError):
        NormalizedBBox(x1=0.5, y1=0.2, x2=0.5, y2=0.8)

    with pytest.raises(ValidationError):
        NormalizedBBox(x1=0.6, y1=0.2, x2=0.4, y2=0.8)

    with pytest.raises(ValidationError):
        NormalizedBBox(x1=0.1, y1=0.7, x2=0.4, y2=0.5)

    with pytest.raises(ValidationError):
        NormalizedBBox(x1=-0.01, y1=0.2, x2=0.4, y2=0.8)

    with pytest.raises(ValidationError):
        NormalizedBBox(x1=0.1, y1=0.2, x2=1.05, y2=0.8)


def test_grading_result_defaults_and_json_roundtrip() -> None:
    result = _sample_grading_result()
    assert result.schema_version == SCHEMA_VERSION
    assert result.scale == GradingScale.PSA

    minimal = GradingResult(
        quality_checks=[],
        centering_front=result.centering_front,
        centering_back=result.centering_back,
        subgrades=result.subgrades,
        predicted_grade=9.0,
        grade_probabilities={"9": 1.0},
        model_bundle_version="v0.1.0-mvp",
    )
    assert minimal.defects == []
    assert minimal.identified_card is None
    assert minimal.roi is None

    payload = result.model_dump_json()
    restored = GradingResult.model_validate_json(payload)
    assert restored == result


def test_grading_result_rejects_out_of_range_grade() -> None:
    result = _sample_grading_result()
    data = result.model_dump()
    data["predicted_grade"] = 10.5
    with pytest.raises(ValidationError):
        GradingResult.model_validate(data)

    data["predicted_grade"] = 0.5
    with pytest.raises(ValidationError):
        GradingResult.model_validate(data)


def test_subgrades_and_quality_validation() -> None:
    with pytest.raises(ValidationError):
        SubGrades(centering=10.5, corners=9.0, edges=9.0, surface=9.0)

    with pytest.raises(ValidationError):
        ImageQualityCheck(
            side=CardSide.FRONT,
            is_acceptable=False,
            blur_score=15.0,
            glare_ratio=1.2,
            rejection_reason="glare",
        )
