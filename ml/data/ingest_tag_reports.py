"""CLI-скрипт извлечения метаданных и скачивания сканов из отчётов TAG (ZIP/папка).

Читает ``metadata.json`` из архива (например, ``data/raw/tag_reports_dataset.zip``)
или директории, фильтрует карты Pokémon с валидным грейдом ``tag_grade``,
идемпотентно скачивает парные сканы ``front_main`` и ``back_main`` и формирует
JSONL-манифест, совместимый с ``ml/data/register_dataset_samples.py``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

ImageVariant = Literal["main", "composite"]
DEFAULT_SOURCE_NAME = "tag_reports_v1"
DEFAULT_TIMEOUT_SEC = 20.0
DEFAULT_WORKERS = 16
DEFAULT_RETRIES = 2
DEFAULT_MAX_SIDE = 2100
_POKEMON_CATEGORIES = frozenset({"pokémon", "pokemon"})


@dataclass(frozen=True, slots=True)
class TagSampleRecord:
    """Нормализованная запись одного отчёта TAG до/после скачивания."""

    certificate: str
    ground_truth_grade: float
    front_url: str
    back_url: str
    card_name: str | None = None
    set_name: str | None = None
    card_number: str | None = None


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Сводный отчёт загрузки и формирования манифеста TAG."""

    total_metadata: int
    valid_records: int
    skipped_invalid: int
    downloaded_files: int
    skipped_existing: int
    failed_downloads: int
    manifest_rows: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Возвращает JSON-сериализуемый словарь отчёта."""
        return {
            "total_metadata": self.total_metadata,
            "valid_records": self.valid_records,
            "skipped_invalid": self.skipped_invalid,
            "downloaded_files": self.downloaded_files,
            "skipped_existing": self.skipped_existing,
            "failed_downloads": self.failed_downloads,
            "manifest_rows": self.manifest_rows,
            "errors": list(self.errors),
        }


def parse_tag_metadata(
    payload: dict[str, Any],
    *,
    image_variant: ImageVariant = "main",
) -> TagSampleRecord | None:
    """Парсит словарь ``metadata.json`` TAG; возвращает ``None`` для неподходящих записей."""
    card = payload.get("card")
    if not isinstance(card, dict):
        return None
    category = str(card.get("category") or "").strip().lower()
    if category not in _POKEMON_CATEGORIES:
        return None

    cert = str(payload.get("certificate") or "").strip()
    if not cert:
        return None

    labels = payload.get("labels")
    if not isinstance(labels, dict):
        return None
    raw_grade = labels.get("tag_grade")
    if raw_grade is None or isinstance(raw_grade, bool):
        return None
    try:
        grade = float(raw_grade)
    except (TypeError, ValueError):
        return None
    if not (1.0 <= grade <= 10.0):
        return None

    images = payload.get("images")
    if not isinstance(images, dict):
        return None
    front_key = "front_main" if image_variant == "main" else "front_surface_composite"
    back_key = "back_main" if image_variant == "main" else "back_surface_composite"
    front_url = str(images.get(front_key) or "").strip()
    back_url = str(images.get(back_key) or "").strip()
    if not front_url or not back_url:
        return None

    return TagSampleRecord(
        certificate=cert,
        ground_truth_grade=round(grade, 1),
        front_url=front_url,
        back_url=back_url,
        card_name=str(card.get("name") or "").strip() or None,
        set_name=str(card.get("set") or "").strip() or None,
        card_number=str(card.get("number") or "").strip() or None,
    )


def load_tag_records(
    source_path: Path,
    *,
    image_variant: ImageVariant = "main",
    limit: int | None = None,
) -> tuple[list[TagSampleRecord], int, int]:
    """Читает записи TAG из ``.zip`` или директории. Возвращает (records, total_files, skipped)."""
    if not source_path.exists():
        raise FileNotFoundError(f"Источник TAG-отчётов не найден: {source_path}")

    raw_items: list[bytes] = []
    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(source_path, "r") as zf:
            names = sorted(n for n in zf.namelist() if n.endswith("metadata.json"))
            for name in names:
                raw_items.append(zf.read(name))
    elif source_path.is_dir():
        paths = sorted(source_path.rglob("metadata.json"))
        for path in paths:
            raw_items.append(path.read_bytes())
    else:
        raise ValueError(f"Ожидался .zip или директория: {source_path}")

    records: list[TagSampleRecord] = []
    seen_certs: set[str] = set()
    skipped = 0
    for raw in raw_items:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            skipped += 1
            continue
        if not isinstance(payload, dict):
            skipped += 1
            continue
        rec = parse_tag_metadata(payload, image_variant=image_variant)
        if rec is None or rec.certificate in seen_certs:
            skipped += 1
            continue
        seen_certs.add(rec.certificate)
        records.append(rec)
        if limit is not None and len(records) >= limit:
            break

    return records, len(raw_items), skipped


def _save_validated_image(data: bytes, dest: Path, *, max_side: int | None) -> bool:
    if not data:
        return False
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    if max_side is not None and max_side > 0 and max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(tmp_path, format="JPEG", quality=92, optimize=True)
    elif max_side is not None and max_side > 0:
        # Keep original bytes if already within max_side
        tmp_path.write_bytes(data)
    else:
        tmp_path.write_bytes(data)
    tmp_path.replace(dest)
    return True


def _default_fetcher(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PokeGrader-TAG-Ingest/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_one(
    url: str,
    dest: Path,
    *,
    fetcher: Callable[[str, float], bytes],
    timeout: float,
    retries: int,
    max_side: int | None,
) -> tuple[str, str | None]:
    """Скачивает один файл, если его ещё нет локально ('skipped'|'downloaded'|'failed')."""
    if dest.is_file() and dest.stat().st_size > 0:
        return "skipped", None

    last_err: str | None = None
    for attempt in range(retries + 1):
        try:
            data = fetcher(url, timeout)
            if not _save_validated_image(data, dest, max_side=max_side):
                last_err = f"Некорректное изображение: {url}"
                continue
            return "downloaded", None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))

    return "failed", last_err


def ingest_tag_reports(
    source_path: Path,
    output_dir: Path,
    manifest_path: Path,
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
    image_variant: ImageVariant = "main",
    workers: int = DEFAULT_WORKERS,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    retries: int = DEFAULT_RETRIES,
    max_side: int | None = DEFAULT_MAX_SIDE,
    limit: int | None = None,
    fetcher: Callable[[str, float], bytes] | None = None,
) -> IngestReport:
    """Скачивает TAG-сканы и записывает JSONL-манифест для ``register_dataset_samples.py``."""
    records, total_metadata, skipped_invalid = load_tag_records(
        source_path,
        image_variant=image_variant,
        limit=limit,
    )
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    fetch_fn = fetcher or _default_fetcher

    results: dict[tuple[str, str], tuple[str, str | None]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {}
        for rec in records:
            front_dest = images_dir / f"{rec.certificate}_front.jpg"
            back_dest = images_dir / f"{rec.certificate}_back.jpg"
            future_map[
                pool.submit(
                    _download_one,
                    rec.front_url,
                    front_dest,
                    fetcher=fetch_fn,
                    timeout=timeout,
                    retries=retries,
                    max_side=max_side,
                )
            ] = (rec.certificate, "front")
            future_map[
                pool.submit(
                    _download_one,
                    rec.back_url,
                    back_dest,
                    fetcher=fetch_fn,
                    timeout=timeout,
                    retries=retries,
                    max_side=max_side,
                )
            ] = (rec.certificate, "back")

        for fut in as_completed(future_map):
            key = future_map[fut]
            results[key] = fut.result()

    downloaded_files = 0
    skipped_existing = 0
    failed_downloads = 0
    errors: list[str] = []
    manifest_lines: list[str] = []

    for rec in records:
        f_status, f_err = results[(rec.certificate, "front")]
        b_status, b_err = results[(rec.certificate, "back")]
        for status, err in ((f_status, f_err), (b_status, b_err)):
            if status == "downloaded":
                downloaded_files += 1
            elif status == "skipped":
                skipped_existing += 1
            else:
                failed_downloads += 1
                if err and len(errors) < 50:
                    errors.append(f"{rec.certificate}: {err}")

        if f_status == "failed" or b_status == "failed":
            continue

        row = {
            "image": f"images/{rec.certificate}_front.jpg",
            "back_image": f"images/{rec.certificate}_back.jpg",
            "source": source_name,
            "source_cert_number": rec.certificate,
            "grading_company": "TAG",
            "ground_truth_grade": rec.ground_truth_grade,
            "is_slabbed": True,
            "quality_flag": "ok",
        }
        manifest_lines.append(json.dumps(row, ensure_ascii=False))

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(manifest_lines) + ("\n" if manifest_lines else "")
    manifest_path.write_text(content, encoding="utf-8")

    return IngestReport(
        total_metadata=total_metadata,
        valid_records=len(records),
        skipped_invalid=skipped_invalid,
        downloaded_files=downloaded_files,
        skipped_existing=skipped_existing,
        failed_downloads=failed_downloads,
        manifest_rows=len(manifest_lines),
        errors=tuple(errors),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Скачивает сканы TAG из ZIP/папки и формирует JSONL-манифест.",
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="Путь к .zip или папке с metadata.json."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Папка датасета (внутри будет images/)."
    )
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Путь к выходному JSONL-манифесту."
    )
    parser.add_argument(
        "--source-name", type=str, default=DEFAULT_SOURCE_NAME, help="Поле source в манифесте."
    )
    parser.add_argument(
        "--image-variant",
        choices=("main", "composite"),
        default="main",
        help="Какие изображения скачивать (front_main/back_main или surface_composite).",
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="Число потоков скачивания."
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SEC, help="Таймаут HTTP-запроса (сек)."
    )
    parser.add_argument(
        "--retries", type=int, default=DEFAULT_RETRIES, help="Повторы при ошибке скачивания."
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help="Макс. сторона изображения в px (0 — без сжатия, по умолчанию 2100).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Ограничить число карт (для теста)."
    )
    parser.add_argument("--report", type=Path, default=None, help="Путь к JSON-отчёту.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    try:
        report = ingest_tag_reports(
            args.source,
            args.output_dir,
            args.manifest,
            source_name=args.source_name,
            image_variant=args.image_variant,
            workers=args.workers,
            timeout=args.timeout,
            retries=args.retries,
            max_side=args.max_side if args.max_side > 0 else None,
            limit=args.limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    print(payload)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    return 0 if report.manifest_rows > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
