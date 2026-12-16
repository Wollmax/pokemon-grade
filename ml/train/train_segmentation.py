"""CLI-скрипт обучения YOLOv11s-seg для сегментации контура карты по YAML-конфигу."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("ml/configs/segmentation_yolo11s.yaml")


@dataclass(frozen=True, slots=True)
class SegmentationTrainSummary:
    """Сводка результатов обучения и валидации YOLOv11s-seg."""

    best_weights_path: Path
    save_dir: Path
    metrics: dict[str, float]
    hyperparams: dict[str, Any]


def load_train_config(config_path: Path) -> dict[str, Any]:
    """Загружает и валидирует YAML-конфиг обучения."""
    if not config_path.is_file():
        raise FileNotFoundError(f"YAML-конфиг не найден: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Ожидался словарь в YAML-конфиге {config_path}")
    if "model" not in raw or "data" not in raw:
        raise ValueError("В конфиге обучения обязательны поля 'model' и 'data'.")
    return dict(raw)


def _extract_metrics(results: Any) -> dict[str, float]:
    """Извлекает ключевые метрики сегментации и детекции из объекта результатов Ultralytics."""
    results_dict: dict[str, Any] = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        results_dict = results.results_dict

    def _pick(keys: tuple[str, ...]) -> float | None:
        for key in keys:
            if key in results_dict and results_dict[key] is not None:
                return round(float(results_dict[key]), 6)
        return None

    extracted: dict[str, float] = {}
    mapping = {
        "mAP50(M)": ("metrics/mAP50(M)", "mAP50(M)"),
        "mAP50-95(M)": ("metrics/mAP50-95(M)", "mAP50-95(M)"),
        "mAP50(B)": ("metrics/mAP50(B)", "mAP50(B)"),
        "mAP50-95(B)": ("metrics/mAP50-95(B)", "mAP50-95(B)"),
        "precision(M)": ("metrics/precision(M)", "precision(M)"),
        "recall(M)": ("metrics/recall(M)", "recall(M)"),
    }
    for out_key, candidates in mapping.items():
        val = _pick(candidates)
        if val is not None:
            extracted[out_key] = val
    return extracted


def train_segmentation(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    data_override: Path | None = None,
    epochs_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | int | None = None,
    name_override: str | None = None,
) -> SegmentationTrainSummary:
    """Запускает обучение `ultralytics.YOLO` по YAML-конфигу с AMP."""
    from ultralytics import YOLO

    cfg = load_train_config(config_path)
    model_name = str(cfg.pop("model"))
    if data_override is not None:
        cfg["data"] = str(data_override)
    if epochs_override is not None:
        cfg["epochs"] = epochs_override
    if batch_override is not None:
        cfg["batch"] = batch_override
    if device_override is not None:
        cfg["device"] = device_override
    if name_override is not None:
        cfg["name"] = name_override

    # Гарантируем обязательный AMP согласно правилам AGENTS.md под 8 GB VRAM.
    cfg["amp"] = bool(cfg.get("amp", True))

    logger.info("Старт обучения %s с параметрами: %s", model_name, cfg)
    model = YOLO(model_name)
    results = model.train(**cfg)

    save_dir = Path(
        getattr(
            results,
            "save_dir",
            Path(cfg.get("project", "runs/segment")) / str(cfg.get("name", "train")),
        )
    )
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        last_weights = save_dir / "weights" / "last.pt"
        if last_weights.is_file():
            best_weights = last_weights

    metrics = _extract_metrics(results)

    # При наличии test-сплита в data.yaml дополнительно прогоняем оценку на test.
    data_yaml_path = Path(str(cfg["data"]))
    if data_yaml_path.is_file():
        data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
        if isinstance(data_cfg, dict) and "test" in data_cfg and best_weights.is_file():
            test_model = YOLO(str(best_weights))
            test_res = test_model.val(
                data=str(data_yaml_path),
                split="test",
                imgsz=int(cfg.get("imgsz", 640)),
                batch=int(cfg.get("batch", 16)),
                device=cfg.get("device", 0),
                plots=False,
            )
            test_metrics = _extract_metrics(test_res)
            for k, v in test_metrics.items():
                metrics[f"test_{k}"] = v

    summary_payload = {
        "best_weights": str(best_weights),
        "save_dir": str(save_dir),
        "metrics": metrics,
        "hyperparams": cfg,
    }
    (save_dir / "train_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return SegmentationTrainSummary(
        best_weights_path=best_weights,
        save_dir=save_dir,
        metrics=metrics,
        hyperparams=cfg,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение YOLOv11s-seg по YAML-конфигу.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    device: str | int | None = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)
    summary = train_segmentation(
        config_path=args.config,
        data_override=args.data,
        epochs_override=args.epochs,
        batch_override=args.batch,
        device_override=device,
        name_override=args.name,
    )
    print(f"Best weights: {summary.best_weights_path}")
    print(f"Metrics: {json.dumps(summary.metrics, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
