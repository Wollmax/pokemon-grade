"""CLI-скрипт слепого теста MVP (/api/v1/grade или офлайн JSONL) и таблицы ошибок."""

from __future__ import annotations

import argparse
import csv
import json
import math
import mimetypes
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import numpy as np
from pydantic import ValidationError

from shared.contracts import GradingResult, GradingScale

MVP_WITHIN_1_THRESHOLD: float = 0.85
MVP_LATENCY_P95_MS: float = 5000.0

CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "actual_grade",
    "predicted_grade",
    "abs_error",
    "signed_error",
    "p_psa10",
    "p_psa9",
    "defects_count",
    "centering_front_score",
    "centering_back_score",
    "latency_ms",
    "is_psa_9_vs_10_miss",
    "error",
)


@dataclass(frozen=True)
class BlindSample:
    """Одна запись отложенной тестовой выборки из входного JSONL-манифеста."""

    sample_id: str
    front_image: str
    back_image: str
    ground_truth_grade: float
    is_slabbed: bool = True
    scale: GradingScale = GradingScale.PSA
    source_cert_number: str | None = None


@dataclass(frozen=True)
class SampleEvalRow:
    """Результат оценки одной карты (или зафиксированная ошибка)."""

    sample_id: str
    actual_grade: float
    predicted_grade: float | None = None
    abs_error: float | None = None
    signed_error: float | None = None
    p_psa10: float | None = None
    p_psa9: float | None = None
    defects_count: int | None = None
    centering_front_score: float | None = None
    centering_back_score: float | None = None
    latency_ms: float | None = None
    is_psa_9_vs_10_miss: bool = False
    error: str | None = None


@dataclass(frozen=True)
class BlindEvalReport:
    """Итоговый отчёт приёмки MVP по слепому тесту."""

    total: int
    evaluated: int
    failed: int
    within_1_acc: float
    exact_acc: float
    mae: float
    rmse: float
    qwk: float
    psa_9_vs_10: dict[str, int]
    latency_ms: dict[str, float | None]
    meets_mvp_criteria: bool
    manifest_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Преобразует отчёт в JSON-сериализуемый словарь."""
        return asdict(self)


def compute_qwk(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    min_grade: int = 1,
    max_grade: int = 10,
) -> float:
    """Считает Quadratic Weighted Kappa по округлённым целым классам [min_grade, max_grade]."""
    if len(actual) != len(predicted):
        raise ValueError("Длины actual и predicted должны совпадать")
    if len(actual) == 0 or max_grade <= min_grade:
        return 0.0

    y_true = (
        np.clip(np.rint(np.asarray(actual, dtype=np.float64)), min_grade, max_grade).astype(
            np.int64
        )
        - min_grade
    )
    y_pred = (
        np.clip(np.rint(np.asarray(predicted, dtype=np.float64)), min_grade, max_grade).astype(
            np.int64
        )
        - min_grade
    )

    n_classes = max_grade - min_grade + 1
    observed = np.zeros((n_classes, n_classes), dtype=np.float64)
    np.add.at(observed, (y_true, y_pred), 1.0)

    idx_i, idx_j = np.indices((n_classes, n_classes), dtype=np.float64)
    weights = ((idx_i - idx_j) ** 2) / float((n_classes - 1) ** 2)

    hist_true = observed.sum(axis=1)
    hist_pred = observed.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / float(len(y_true))

    denominator = float(np.sum(weights * expected))
    if denominator == 0.0:
        return 0.0
    numerator = float(np.sum(weights * observed))
    return float(1.0 - numerator / denominator)


def _parse_manifest_record(raw: object, line_no: int) -> BlindSample:
    """Валидирует и преобразует один JSON-объект манифеста в BlindSample."""
    if not isinstance(raw, dict):
        raise ValueError(f"Строка {line_no}: ожидался JSON-объект")

    sample_id = raw.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError(f"Строка {line_no}: поле 'sample_id' должно быть непустой строкой")

    front_image = raw.get("front_image")
    if not isinstance(front_image, str) or not front_image.strip():
        raise ValueError(f"Строка {line_no}: поле 'front_image' должно быть непустой строкой")

    back_image = raw.get("back_image")
    if not isinstance(back_image, str) or not back_image.strip():
        raise ValueError(f"Строка {line_no}: поле 'back_image' должно быть непустой строкой")

    grade_raw = raw.get("ground_truth_grade")
    if isinstance(grade_raw, bool) or not isinstance(grade_raw, int | float):
        raise ValueError(f"Строка {line_no}: поле 'ground_truth_grade' должно быть числом")
    grade = float(grade_raw)
    if not math.isfinite(grade) or grade < 1.0 or grade > 10.0:
        raise ValueError(
            f"Строка {line_no}: 'ground_truth_grade' ({grade}) должен быть в диапазоне [1.0, 10.0]"
        )

    is_slabbed = raw.get("is_slabbed", True)
    if not isinstance(is_slabbed, bool):
        raise ValueError(f"Строка {line_no}: поле 'is_slabbed' должно быть bool")

    scale_raw = raw.get("scale", GradingScale.PSA.value)
    if not isinstance(scale_raw, str):
        raise ValueError(f"Строка {line_no}: поле 'scale' должно быть строкой")
    try:
        scale = GradingScale(scale_raw)
    except ValueError as exc:
        raise ValueError(f"Строка {line_no}: некорректная шкала '{scale_raw}'") from exc

    cert_raw = raw.get("source_cert_number")
    if cert_raw is not None and not isinstance(cert_raw, str):
        raise ValueError(
            f"Строка {line_no}: поле 'source_cert_number' должно быть строкой или null"
        )

    return BlindSample(
        sample_id=sample_id,
        front_image=front_image,
        back_image=back_image,
        ground_truth_grade=grade,
        is_slabbed=is_slabbed,
        scale=scale,
        source_cert_number=cert_raw,
    )


def load_blind_manifest(manifest_path: str | Path) -> tuple[list[BlindSample], list[str]]:
    """Читает JSONL-манифест отложенной выборки, собирая битые строки в manifest_errors."""
    samples: list[BlindSample] = []
    manifest_errors: list[str] = []
    path = Path(manifest_path)

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                samples.append(_parse_manifest_record(payload, line_no))
            except (json.JSONDecodeError, ValueError) as exc:
                manifest_errors.append(f"Строка {line_no}: {exc}")

    return samples, manifest_errors


def _build_eval_row(
    sample: BlindSample,
    result: GradingResult,
    latency_ms: float | None,
) -> SampleEvalRow:
    """Формирует SampleEvalRow из валидированного ответа GradingResult."""
    predicted = float(result.predicted_grade)
    actual = float(sample.ground_truth_grade)
    signed_error = predicted - actual
    abs_error = abs(signed_error)

    p_psa10_raw = result.grade_probabilities.get("10")
    p_psa9_raw = result.grade_probabilities.get("9")
    p_psa10 = float(p_psa10_raw) if p_psa10_raw is not None else None
    p_psa9 = float(p_psa9_raw) if p_psa9_raw is not None else None

    actual_round = int(round(actual))
    pred_round = int(round(predicted))
    is_9_vs_10_miss = (actual_round == 9 and pred_round == 10) or (
        actual_round == 10 and pred_round == 9
    )

    return SampleEvalRow(
        sample_id=sample.sample_id,
        actual_grade=actual,
        predicted_grade=predicted,
        abs_error=abs_error,
        signed_error=signed_error,
        p_psa10=p_psa10,
        p_psa9=p_psa9,
        defects_count=len(result.defects),
        centering_front_score=float(result.centering_front.score_10),
        centering_back_score=float(result.centering_back.score_10),
        latency_ms=latency_ms,
        is_psa_9_vs_10_miss=is_9_vs_10_miss,
        error=None,
    )


def _resolve_image_path(image_ref: str, images_dir: Path | None) -> Path:
    """Резолвит относительный путь изображения относительно images_dir."""
    path = Path(image_ref)
    if not path.is_absolute() and images_dir is not None:
        return images_dir / path
    return path


def evaluate_via_api(
    samples: Sequence[BlindSample],
    *,
    api_url: str,
    images_dir: Path | None = None,
    grading_fee_usd: float = 25.0,
    timeout_sec: float = 30.0,
    client: httpx.Client | None = None,
) -> list[SampleEvalRow]:
    """Прогоняет выборку через HTTP POST /api/v1/grade и валидирует GradingResult."""
    rows: list[SampleEvalRow] = []
    owns_client = client is None
    active_client = client if client is not None else httpx.Client(timeout=timeout_sec)

    try:
        for sample in samples:
            front_path = _resolve_image_path(sample.front_image, images_dir)
            back_path = _resolve_image_path(sample.back_image, images_dir)

            if not front_path.is_file():
                rows.append(
                    SampleEvalRow(
                        sample_id=sample.sample_id,
                        actual_grade=sample.ground_truth_grade,
                        error=f"Файл front_image не найден: {front_path}",
                    )
                )
                continue
            if not back_path.is_file():
                rows.append(
                    SampleEvalRow(
                        sample_id=sample.sample_id,
                        actual_grade=sample.ground_truth_grade,
                        error=f"Файл back_image не найден: {back_path}",
                    )
                )
                continue

            front_mime = mimetypes.guess_type(front_path.name)[0] or "application/octet-stream"
            back_mime = mimetypes.guess_type(back_path.name)[0] or "application/octet-stream"
            files = {
                "front": (front_path.name, front_path.read_bytes(), front_mime),
                "back": (back_path.name, back_path.read_bytes(), back_mime),
            }
            data = {
                "scale": sample.scale.value,
                "is_slabbed": "true" if sample.is_slabbed else "false",
                "grading_fee_usd": str(grading_fee_usd),
            }

            t0 = time.perf_counter()
            try:
                response = active_client.post(api_url, files=files, data=data, timeout=timeout_sec)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if response.status_code != 200:
                    rows.append(
                        SampleEvalRow(
                            sample_id=sample.sample_id,
                            actual_grade=sample.ground_truth_grade,
                            latency_ms=latency_ms,
                            error=f"HTTP {response.status_code}: {response.text[:200]}",
                        )
                    )
                    continue
                result = GradingResult.model_validate(response.json())
            except (httpx.HTTPError, ValidationError, ValueError) as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                rows.append(
                    SampleEvalRow(
                        sample_id=sample.sample_id,
                        actual_grade=sample.ground_truth_grade,
                        latency_ms=latency_ms,
                        error=str(exc),
                    )
                )
                continue

            rows.append(_build_eval_row(sample, result, latency_ms))
    finally:
        if owns_client:
            active_client.close()

    return rows


def evaluate_from_predictions(
    samples: Sequence[BlindSample],
    predictions_path: str | Path,
) -> list[SampleEvalRow]:
    """Оценивает выборку по готовому JSONL-файлу с предсказаниями GradingResult."""
    predictions_by_id: dict[str, tuple[GradingResult | None, float | None, str | None]] = {}
    path = Path(predictions_path)

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                # Битая строка без читаемого sample_id не может быть сопоставлена напрямую,
                # поэтому пропускаем её (отсутствующий sample_id отразится как ошибка).
                _ = (line_no, exc)
                continue

            if not isinstance(payload, dict):
                continue
            sample_id = payload.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                continue

            latency_raw = payload.get("latency_ms")
            latency_ms: float | None = None
            if latency_raw is not None:
                if isinstance(latency_raw, bool) or not isinstance(latency_raw, int | float):
                    predictions_by_id[sample_id] = (
                        None,
                        None,
                        f"Строка {line_no}: некорректное значение latency_ms",
                    )
                    continue
                latency_ms = float(latency_raw)

            try:
                result = GradingResult.model_validate(payload.get("result"))
            except ValidationError as exc:
                predictions_by_id[sample_id] = (None, latency_ms, str(exc))
                continue

            predictions_by_id[sample_id] = (result, latency_ms, None)

    rows: list[SampleEvalRow] = []
    for sample in samples:
        entry = predictions_by_id.get(sample.sample_id)
        if entry is None:
            rows.append(
                SampleEvalRow(
                    sample_id=sample.sample_id,
                    actual_grade=sample.ground_truth_grade,
                    error=f"Отсутствует предсказание для sample_id='{sample.sample_id}'",
                )
            )
            continue

        result, latency_ms, err = entry
        if err is not None or result is None:
            rows.append(
                SampleEvalRow(
                    sample_id=sample.sample_id,
                    actual_grade=sample.ground_truth_grade,
                    latency_ms=latency_ms,
                    error=err or "Неизвестная ошибка валидации",
                )
            )
            continue

        rows.append(_build_eval_row(sample, result, latency_ms))

    return rows


def build_blind_eval_report(
    rows: Sequence[SampleEvalRow],
    *,
    manifest_errors: Sequence[str] = (),
) -> BlindEvalReport:
    """Рассчитывает метрики приёмки MVP и матрицу ошибок PSA 9 vs 10."""
    total = len(rows)
    valid_rows = [r for r in rows if r.error is None and r.predicted_grade is not None]
    evaluated = len(valid_rows)
    failed = total - evaluated

    if evaluated > 0:
        actuals = np.asarray([r.actual_grade for r in valid_rows], dtype=np.float64)
        preds = np.asarray([r.predicted_grade for r in valid_rows], dtype=np.float64)
        diffs = preds - actuals
        abs_diffs = np.abs(diffs)

        within_1_acc = float(np.mean(abs_diffs <= 1.0))
        exact_acc = float(np.mean(abs_diffs < 1e-6))
        mae = float(np.mean(abs_diffs))
        rmse = float(np.sqrt(np.mean(diffs**2)))
        qwk = compute_qwk(actuals, preds)
    else:
        within_1_acc = 0.0
        exact_acc = 0.0
        mae = 0.0
        rmse = 0.0
        qwk = 0.0

    actual_9_pred_9 = 0
    actual_9_pred_10 = 0
    actual_10_pred_9 = 0
    actual_10_pred_10 = 0
    for row in valid_rows:
        if row.predicted_grade is None:
            continue
        actual_round = int(round(row.actual_grade))
        pred_round = int(round(row.predicted_grade))
        if actual_round == 9 and pred_round == 9:
            actual_9_pred_9 += 1
        elif actual_round == 9 and pred_round == 10:
            actual_9_pred_10 += 1
        elif actual_round == 10 and pred_round == 9:
            actual_10_pred_9 += 1
        elif actual_round == 10 and pred_round == 10:
            actual_10_pred_10 += 1

    psa_9_vs_10 = {
        "actual_9_pred_9": actual_9_pred_9,
        "actual_9_pred_10": actual_9_pred_10,
        "actual_10_pred_9": actual_10_pred_9,
        "actual_10_pred_10": actual_10_pred_10,
        "boundary_misses": actual_9_pred_10 + actual_10_pred_9,
    }

    latencies = [r.latency_ms for r in valid_rows if r.latency_ms is not None]
    if latencies:
        lat_arr = np.asarray(latencies, dtype=np.float64)
        latency_stats: dict[str, float | None] = {
            "mean": float(np.mean(lat_arr)),
            "p50": float(np.percentile(lat_arr, 50)),
            "p95": float(np.percentile(lat_arr, 95)),
        }
    else:
        latency_stats = {"mean": None, "p50": None, "p95": None}

    latency_p95 = latency_stats["p95"]
    meets_mvp = (
        evaluated > 0
        and failed == 0
        and within_1_acc >= MVP_WITHIN_1_THRESHOLD
        and (latency_p95 is None or latency_p95 <= MVP_LATENCY_P95_MS)
    )

    return BlindEvalReport(
        total=total,
        evaluated=evaluated,
        failed=failed,
        within_1_acc=within_1_acc,
        exact_acc=exact_acc,
        mae=mae,
        rmse=rmse,
        qwk=qwk,
        psa_9_vs_10=psa_9_vs_10,
        latency_ms=latency_stats,
        meets_mvp_criteria=meets_mvp,
        manifest_errors=list(manifest_errors),
    )


def write_errors_csv(rows: Sequence[SampleEvalRow], csv_path: str | Path) -> None:
    """Сохраняет таблицу ошибок в CSV, отсортированную по убыванию abs_error (failed сверху)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sorted_rows = sorted(
        rows,
        key=lambda r: (
            0 if (r.error is not None or r.abs_error is None) else 1,
            -(r.abs_error if r.abs_error is not None else 0.0),
            r.sample_id,
        ),
    )

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow(
                {
                    "sample_id": row.sample_id,
                    "actual_grade": row.actual_grade,
                    "predicted_grade": row.predicted_grade,
                    "abs_error": row.abs_error,
                    "signed_error": row.signed_error,
                    "p_psa10": row.p_psa10,
                    "p_psa9": row.p_psa9,
                    "defects_count": row.defects_count,
                    "centering_front_score": row.centering_front_score,
                    "centering_back_score": row.centering_back_score,
                    "latency_ms": row.latency_ms,
                    "is_psa_9_vs_10_miss": row.is_psa_9_vs_10_miss,
                    "error": row.error or "",
                }
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Слепой тест MVP PokeGrader AI (/api/v1/grade или офлайн JSONL)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Путь к JSONL-манифесту отложенной тестовой выборки.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--api-url",
        type=str,
        help="URL эндпоинта /api/v1/grade.",
    )
    mode_group.add_argument(
        "--predictions-jsonl",
        type=Path,
        help="Путь к JSONL-файлу с готовыми ответами GradingResult.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Корневая папка для относительных путей front_image/back_image.",
    )
    parser.add_argument(
        "--grading-fee",
        type=float,
        default=25.0,
        help="Стоимость грейдинга (USD) для формы API (по умолчанию 25.0).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Таймаут HTTP-запроса в секундах (по умолчанию 30.0).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь для сохранения итогового JSON-отчёта.",
    )
    parser.add_argument(
        "--errors-csv",
        type=Path,
        default=None,
        help="Путь для сохранения CSV-таблицы ошибок.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI-скрипта слепого теста."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    samples, manifest_errors = load_blind_manifest(args.manifest)

    if args.api_url is not None:
        rows = evaluate_via_api(
            samples,
            api_url=args.api_url,
            images_dir=args.images_dir,
            grading_fee_usd=args.grading_fee,
            timeout_sec=args.timeout,
        )
    else:
        rows = evaluate_from_predictions(samples, args.predictions_jsonl)

    report = build_blind_eval_report(rows, manifest_errors=manifest_errors)
    report_json = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(report_json + "\n")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_json + "\n", encoding="utf-8")

    if args.errors_csv is not None:
        write_errors_csv(rows, args.errors_csv)

    if report.evaluated > 0 and report.failed == 0 and not report.manifest_errors:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
