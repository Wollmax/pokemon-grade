"""CLI-утилита разбиения `dataset_samples` (train/val/test) и экспорта локального манифеста."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.db import get_db_connection  # noqa: E402
from ml.data.split_manifest import (  # noqa: E402
    DEFAULT_DB_BATCH_SIZE,
    DEFAULT_MIN_STRATUM_GROUPS,
    MissingDependencyError,
    SplitManifestError,
    SplitRatios,
    build_manifest_records,
    export_manifest,
    fetch_dataset_samples,
    fetch_defect_annotations,
    format_split_report,
    plan_stratified_group_split,
    resolve_output_paths,
    update_sample_splits,
)

DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "dataset_manifest.jsonl"


def parse_ratios(raw_values: Sequence[str]) -> SplitRatios:
    """Разбирает аргумент `--ratios` вида `0.7 0.15 0.15` или `0.7,0.15,0.15`."""
    tokens: list[str] = []
    for item in raw_values:
        for part in item.replace("/", ",").split(","):
            stripped = part.strip()
            if stripped:
                tokens.append(stripped)

    if len(tokens) != 3:
        raise ValueError(
            f"Ожидались ровно 3 числа для train/val/test, получено {len(tokens)}: {raw_values}"
        )
    train_r, val_r, test_r = (float(token) for token in tokens)
    return SplitRatios(train=train_r, val=val_r, test=test_r)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Стратифицированное групповое разбиение `dataset_samples` (train/val/test) "
            "и выгрузка локального манифеста (.jsonl / .parquet) без утечки карт."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только рассчитать и показать план сплита, без записи в БД и без создания файлов.",
    )
    parser.add_argument(
        "--apply-db",
        action="store_true",
        help="Пакетно обновить колонку `split` в таблице `dataset_samples` в Supabase/PostgreSQL.",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "parquet", "both"),
        default="jsonl",
        dest="manifest_format",
        help="Формат выгружаемого локального манифеста (по умолчанию: jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Путь к файлу или префиксу манифеста "
            "(по умолчанию: data/processed/dataset_manifest.jsonl)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed для воспроизводимого разбиения (по умолчанию: 42).",
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        default=["0.7", "0.15", "0.15"],
        metavar="R",
        help="Доли train val test (по умолчанию: 0.7 0.15 0.15; допускается 0.7,0.15,0.15).",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Игнорировать уже сохраненные в БД сплиты и пересчитать все с нуля.",
    )
    parser.add_argument(
        "--min-stratum-groups",
        type=int,
        default=DEFAULT_MIN_STRATUM_GROUPS,
        help="Минимум групп в одной страте грейда до объединения редких грейдов (по умолчанию: 3).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_DB_BATCH_SIZE,
        help="Размер пакета для SQL-запросов и UPDATE (по умолчанию: 200).",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI для разбиения и выгрузки манифеста."""
    load_dotenv()
    args = _build_parser().parse_args(argv)

    try:
        ratios = parse_ratios(args.ratios)
    except ValueError as exc:
        print(f"[ERROR] Некорректные --ratios: {exc}", file=sys.stderr)
        return 2

    try:
        with get_db_connection() as conn:
            samples = fetch_dataset_samples(conn)
            plan = plan_stratified_group_split(
                samples,
                ratios=ratios,
                seed=args.seed,
                preserve_existing=not args.recompute,
                min_stratum_groups=args.min_stratum_groups,
            )

            sample_ids = [sample.id for sample in plan.eligible_samples]
            annotations = fetch_defect_annotations(
                conn,
                sample_ids,
                batch_size=args.batch_size,
            )
            records = build_manifest_records(plan, annotations)
            defect_total = sum(record.defect_count for record in records)

            print(format_split_report(plan, defect_total=defect_total))

            if args.dry_run:
                targets = resolve_output_paths(args.output, args.manifest_format)
                target_list = ", ".join(str(p) for p in targets.values())
                print(
                    f"\n[DRY-RUN] Запись в БД и экспорт файлов пропущены "
                    f"(целевые файлы: {target_list})."
                )
                return 0

            if args.apply_db:
                updated_rows = update_sample_splits(
                    conn,
                    plan,
                    batch_size=args.batch_size,
                )
                print(f"\n[DB] Обновлено строк в dataset_samples: {updated_rows}")
            else:
                print(
                    "\n[DB] Обновление dataset_samples пропущено (передайте --apply-db для записи)."
                )

        written = export_manifest(records, args.output, fmt=args.manifest_format)
        for fmt_name, path in written.items():
            print(f"[EXPORT:{fmt_name}] Записано {len(records)} образцов -> {path}")
        return 0
    except (SplitManifestError, MissingDependencyError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
