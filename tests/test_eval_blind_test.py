"""Офлайн-тесты для ml/train/eval_blind_test.py (без реальной сети и сервера)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import pytest

from ml.train.eval_blind_test import (
    BlindSample,
    SampleEvalRow,
    build_blind_eval_report,
    compute_qwk,
    evaluate_from_predictions,
    evaluate_via_api,
    load_blind_manifest,
    main,
    write_errors_csv,
)
from shared.contracts import GradingScale


def _make_grading_result_dict(
    *,
    predicted_grade: float = 9.0,
    scale: str = "PSA",
    p_10: float = 0.25,
    p_9: float = 0.65,
    defects_count: int = 1,
    centering_front: float = 9.5,
    centering_back: float = 9.0,
) -> dict[str, object]:
    defects = [
        {
            "side": "back",
            "defect_type": "whitening",
            "confidence": 0.9,
            "severity": 0.3,
            "bbox": {"x1": 0.01, "y1": 0.01, "x2": 0.05, "y2": 0.05},
        }
        for _ in range(defects_count)
    ]
    return {
        "schema_version": "1.0.0",
        "scale": scale,
        "identified_card": None,
        "quality_checks": [
            {
                "side": "front",
                "is_acceptable": True,
                "blur_score": 250.0,
                "glare_ratio": 0.01,
                "rejection_reason": None,
            },
            {
                "side": "back",
                "is_acceptable": True,
                "blur_score": 240.0,
                "glare_ratio": 0.01,
                "rejection_reason": None,
            },
        ],
        "centering_front": {
            "side": "front",
            "left_pct": 51.0,
            "right_pct": 49.0,
            "top_pct": 50.0,
            "bottom_pct": 50.0,
            "score_10": centering_front,
        },
        "centering_back": {
            "side": "back",
            "left_pct": 52.0,
            "right_pct": 48.0,
            "top_pct": 51.0,
            "bottom_pct": 49.0,
            "score_10": centering_back,
        },
        "subgrades": {
            "centering": 9.5,
            "corners": 9.0,
            "edges": 9.0,
            "surface": 9.5,
        },
        "defects": defects,
        "predicted_grade": predicted_grade,
        "grade_probabilities": {"10": p_10, "9": p_9, "8": max(0.0, 1.0 - p_10 - p_9)},
        "roi": None,
        "model_bundle_version": "mvp-v0.1",
    }


def _parse_multipart_fields(request: httpx.Request) -> dict[str, tuple[str | None, bytes]]:
    """Простой парсер multipart/form-data из тела httpx.Request для проверки в тестах."""
    content_type = request.headers["content-type"]
    boundary = content_type.split("boundary=")[1].strip('"').encode("ascii")
    parts = request.content.split(b"--" + boundary)
    parsed: dict[str, tuple[str | None, bytes]] = {}
    for part in parts:
        if not part or part in (b"--\r\n", b"--"):
            continue
        if b"\r\n\r\n" not in part:
            continue
        header_bytes, body = part.split(b"\r\n\r\n", 1)
        body = body.removesuffix(b"\r\n")
        headers_text = header_bytes.decode("utf-8", errors="replace")
        name: str | None = None
        filename: str | None = None
        for token in headers_text.split(";"):
            token = token.strip()
            if token.startswith('name="'):
                name = token.split('"', 2)[1]
            elif token.startswith('filename="'):
                filename = token.split('"', 2)[1]
        if name is not None:
            parsed[name] = (filename, body)
    return parsed


def test_compute_qwk_cases() -> None:
    assert compute_qwk([10.0, 9.0, 8.0, 7.0], [10.0, 9.0, 8.0, 7.0]) == pytest.approx(1.0)
    assert compute_qwk([1.0, 2.0, 9.0, 10.0], [10.0, 9.0, 2.0, 1.0]) < 0.0
    # Вырожденный случай: все оценки одинаковые -> знаменатель == 0 -> 0.0
    assert compute_qwk([9.0, 9.0, 9.0], [9.0, 9.0, 9.0]) == 0.0
    assert compute_qwk([], []) == 0.0
    with pytest.raises(ValueError):
        compute_qwk([9.0], [9.0, 10.0])


def test_load_blind_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "blind.jsonl"
    lines = [
        "",
        json.dumps(
            {
                "sample_id": "s1",
                "front_image": "s1_f.jpg",
                "back_image": "s1_b.jpg",
                "ground_truth_grade": 9,
            }
        ),
        json.dumps(
            {
                "sample_id": "s2",
                "front_image": "s2_f.jpg",
                "back_image": "s2_b.jpg",
                "ground_truth_grade": 9.5,
                "is_slabbed": False,
                "scale": "BGS",
                "source_cert_number": "12345",
            }
        ),
        "{not valid json",
        json.dumps(
            {
                "sample_id": "s_bad_grade",
                "front_image": "f.jpg",
                "back_image": "b.jpg",
                "ground_truth_grade": 11.0,
            }
        ),
        json.dumps(
            {
                "sample_id": "s_zero_grade",
                "front_image": "f.jpg",
                "back_image": "b.jpg",
                "ground_truth_grade": 0.5,
            }
        ),
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    samples, errors = load_blind_manifest(manifest)
    assert len(samples) == 2
    assert len(errors) == 3

    assert samples[0].sample_id == "s1"
    assert samples[0].is_slabbed is True
    assert samples[0].scale == GradingScale.PSA
    assert samples[0].ground_truth_grade == 9.0

    assert samples[1].sample_id == "s2"
    assert samples[1].is_slabbed is False
    assert samples[1].scale == GradingScale.BGS
    assert samples[1].source_cert_number == "12345"


def test_evaluate_via_api_mock_transport(tmp_path: Path) -> None:
    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    (images_dir / "ok_f.jpg").write_bytes(b"FRONT_BYTES")
    (images_dir / "ok_b.jpg").write_bytes(b"BACK_BYTES")
    (images_dir / "err_f.jpg").write_bytes(b"ERR_F")
    (images_dir / "err_b.jpg").write_bytes(b"ERR_B")
    (images_dir / "bad_contract_f.jpg").write_bytes(b"BAD_F")
    (images_dir / "bad_contract_b.jpg").write_bytes(b"BAD_B")

    captured_fields: list[dict[str, tuple[str | None, bytes]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fields = _parse_multipart_fields(request)
        captured_fields.append(fields)
        front_name = fields["front"][0]
        if front_name == "ok_f.jpg":
            return httpx.Response(
                200,
                json=_make_grading_result_dict(predicted_grade=10.0, scale="PSA"),
            )
        if front_name == "err_f.jpg":
            return httpx.Response(500, text="Internal error")
        return httpx.Response(200, json={"unexpected": "schema"})

    samples = [
        BlindSample(
            sample_id="ok",
            front_image="ok_f.jpg",
            back_image="ok_b.jpg",
            ground_truth_grade=9.0,
            is_slabbed=False,
            scale=GradingScale.PSA,
        ),
        BlindSample(
            sample_id="http500",
            front_image="err_f.jpg",
            back_image="err_b.jpg",
            ground_truth_grade=8.0,
        ),
        BlindSample(
            sample_id="bad_contract",
            front_image="bad_contract_f.jpg",
            back_image="bad_contract_b.jpg",
            ground_truth_grade=7.0,
        ),
        BlindSample(
            sample_id="missing_file",
            front_image="no_such.jpg",
            back_image="ok_b.jpg",
            ground_truth_grade=9.0,
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = evaluate_via_api(
            samples,
            api_url="http://testserver/api/v1/grade",
            images_dir=images_dir,
            grading_fee_usd=30.0,
            client=client,
        )

    assert len(rows) == 4
    assert rows[0].error is None
    assert rows[0].predicted_grade == 10.0
    assert rows[0].is_psa_9_vs_10_miss is True
    assert rows[0].latency_ms is not None and rows[0].latency_ms >= 0.0

    first_req = captured_fields[0]
    assert first_req["front"] == ("ok_f.jpg", b"FRONT_BYTES")
    assert first_req["back"] == ("ok_b.jpg", b"BACK_BYTES")
    assert first_req["scale"][1] == b"PSA"
    assert first_req["is_slabbed"][1] == b"false"
    assert first_req["grading_fee_usd"][1] == b"30.0"

    assert rows[1].error is not None and "HTTP 500" in rows[1].error
    assert rows[2].error is not None
    assert rows[3].error is not None and "front_image" in rows[3].error


def test_evaluate_from_predictions(tmp_path: Path) -> None:
    preds_path = tmp_path / "preds.jsonl"
    preds_lines = [
        json.dumps(
            {
                "sample_id": "s1",
                "result": _make_grading_result_dict(predicted_grade=9.0),
                "latency_ms": 1200.0,
            }
        ),
        json.dumps(
            {
                "sample_id": "s_invalid",
                "result": {"predicted_grade": 99.0},
                "latency_ms": 500.0,
            }
        ),
    ]
    preds_path.write_text("\n".join(preds_lines) + "\n", encoding="utf-8")

    samples = [
        BlindSample("s1", "f1.jpg", "b1.jpg", 9.0),
        BlindSample("s_invalid", "f2.jpg", "b2.jpg", 8.0),
        BlindSample("s_missing", "f3.jpg", "b3.jpg", 10.0),
    ]
    rows = evaluate_from_predictions(samples, preds_path)
    assert len(rows) == 3
    assert rows[0].error is None
    assert rows[0].predicted_grade == 9.0
    assert rows[0].latency_ms == 1200.0
    assert rows[1].error is not None
    assert rows[2].error is not None and "s_missing" in rows[2].error


def test_build_blind_eval_report_metrics_and_criteria() -> None:
    rows = [
        SampleEvalRow("s1", 9.0, 9.0, 0.0, 0.0, 0.2, 0.7, 1, 9.5, 9.0, 1000.0, False, None),
        SampleEvalRow("s2", 9.0, 10.0, 1.0, 1.0, 0.6, 0.3, 0, 10.0, 9.5, 2000.0, True, None),
        SampleEvalRow("s3", 10.0, 9.0, 1.0, -1.0, 0.4, 0.5, 1, 9.5, 9.0, 3000.0, True, None),
        SampleEvalRow("s4", 10.0, 10.0, 0.0, 0.0, 0.8, 0.1, 0, 10.0, 10.0, 4000.0, False, None),
    ]
    report = build_blind_eval_report(rows)
    assert report.total == 4
    assert report.evaluated == 4
    assert report.failed == 0
    assert report.within_1_acc == pytest.approx(1.0)
    assert report.exact_acc == pytest.approx(0.5)
    assert report.mae == pytest.approx(0.5)
    assert report.rmse == pytest.approx((0.5) ** 0.5)
    assert report.psa_9_vs_10 == {
        "actual_9_pred_9": 1,
        "actual_9_pred_10": 1,
        "actual_10_pred_9": 1,
        "actual_10_pred_10": 1,
        "boundary_misses": 2,
    }
    assert report.latency_ms["mean"] == pytest.approx(2500.0)
    assert report.latency_ms["p50"] == pytest.approx(2500.0)
    assert report.latency_ms["p95"] == pytest.approx(3850.0)
    assert report.meets_mvp_criteria is True

    # Провал по порогу latency p95 > 5000
    slow_rows = [
        *rows[:-1],
        SampleEvalRow("s4", 10.0, 10.0, 0.0, 0.0, 0.8, 0.1, 0, 10.0, 10.0, 9000.0),
    ]
    slow_report = build_blind_eval_report(slow_rows)
    assert slow_report.meets_mvp_criteria is False

    # Провал по порогу within_1_acc < 0.85
    bad_acc_rows = [
        SampleEvalRow("s1", 10.0, 6.0, 4.0, -4.0, 0.0, 0.0, 3, 7.0, 7.0, 1000.0, False, None),
        *rows[1:],
    ]
    bad_acc_report = build_blind_eval_report(bad_acc_rows)
    assert bad_acc_report.within_1_acc == pytest.approx(0.75)
    assert bad_acc_report.meets_mvp_criteria is False


def test_write_errors_csv_and_cli_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = tmp_path / "manifest.jsonl"
    preds = tmp_path / "preds.jsonl"
    report_path = tmp_path / "out" / "report.json"
    csv_path = tmp_path / "out" / "errors.csv"

    manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "a_exact",
                        "front_image": "f1.jpg",
                        "back_image": "b1.jpg",
                        "ground_truth_grade": 9.0,
                    }
                ),
                json.dumps(
                    {
                        "sample_id": "b_miss",
                        "front_image": "f2.jpg",
                        "back_image": "b2.jpg",
                        "ground_truth_grade": 9.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    preds.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "a_exact",
                        "result": _make_grading_result_dict(predicted_grade=9.0),
                        "latency_ms": 1100.0,
                    }
                ),
                json.dumps(
                    {
                        "sample_id": "b_miss",
                        "result": _make_grading_result_dict(predicted_grade=7.5),
                        "latency_ms": 1300.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--manifest",
            str(manifest),
            "--predictions-jsonl",
            str(preds),
            "--report",
            str(report_path),
            "--errors-csv",
            str(csv_path),
        ]
    )
    assert exit_code == 0

    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["evaluated"] == 2
    assert stdout_data["failed"] == 0
    assert report_path.is_file()
    assert report_path.read_text(encoding="utf-8").endswith("\n")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert [r["sample_id"] for r in csv_rows] == ["b_miss", "a_exact"]

    # Проверка сортировки write_errors_csv: failed-строка должна быть самой первой
    write_errors_csv(
        [
            SampleEvalRow("small_err", 9.0, 9.0, 0.0, 0.0),
            SampleEvalRow("big_err", 9.0, 7.0, 2.0, -2.0),
            SampleEvalRow("failed_row", 8.0, error="timeout"),
        ],
        csv_path,
    )
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        sorted_ids = [r["sample_id"] for r in csv.DictReader(fh)]
    assert sorted_ids == ["failed_row", "big_err", "small_err"]

    # Код возврата 1 при наличии ошибки манифеста
    bad_manifest = tmp_path / "bad_manifest.jsonl"
    bad_manifest.write_text(
        manifest.read_text(encoding="utf-8") + "{broken_line\n",
        encoding="utf-8",
    )
    exit_code_err = main(
        [
            "--manifest",
            str(bad_manifest),
            "--predictions-jsonl",
            str(preds),
        ]
    )
    assert exit_code_err == 1
