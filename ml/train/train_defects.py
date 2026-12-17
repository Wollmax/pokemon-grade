"""CLI-скрипт обучения YOLOv11m детектора дефектов по YAML-конфигу с AMP."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from backend.app.inference import DEFECT_CLASS_ORDER

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("ml/configs/defects_yolo11m.yaml")
DEFECT_CLASS_NAMES: tuple[str, ...] = tuple(dt.value for dt in DEFECT_CLASS_ORDER)


@dataclass(frozen=True, slots=True)
class DefectsTrainSummary:
    """Сводка результатов обучения и валидации YOLOv11m детектора дефектов."""

    best_weights_path: Path
    save_dir: Path
    metrics: dict[str, Any]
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


def _extract_detection_metrics(
    results: Any,
    class_names: tuple[str, ...] = DEFECT_CLASS_NAMES,
) -> dict[str, Any]:
    """Извлекает общие и поклассовые метрики детекции из объекта результатов Ultralytics."""
    results_dict: dict[str, Any] = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        results_dict = results.results_dict

    def _pick(keys: tuple[str, ...]) -> float | None:
        for key in keys:
            if key in results_dict and results_dict[key] is not None:
                return round(float(results_dict[key]), 6)
        return None

    extracted: dict[str, Any] = {}
    mapping = {
        "mAP50": ("metrics/mAP50(B)", "mAP50(B)", "mAP50"),
        "mAP50-95": ("metrics/mAP50-95(B)", "mAP50-95(B)", "mAP50-95"),
        "precision": ("metrics/precision(B)", "precision(B)", "precision"),
        "recall": ("metrics/recall(B)", "recall(B)", "recall"),
    }
    for out_key, candidates in mapping.items():
        val = _pick(candidates)
        if val is not None:
            extracted[out_key] = val

    box = getattr(results, "box", None)
    if box is not None:
        ap_class_index = getattr(box, "ap_class_index", None)
        ap50_arr = getattr(box, "ap50", None)
        ap_arr = getattr(box, "ap", None)
        p_arr = getattr(box, "p", None)
        r_arr = getattr(box, "r", None)

        if ap_class_index is not None:
            per_class: dict[str, dict[str, float]] = {}
            for pos, raw_cls_idx in enumerate(ap_class_index):
                cls_idx = int(raw_cls_idx)
                cls_name = (
                    class_names[cls_idx] if 0 <= cls_idx < len(class_names) else f"class_{cls_idx}"
                )
                cls_metrics: dict[str, float] = {}
                if ap50_arr is not None and pos < len(ap50_arr):
                    cls_metrics["mAP50"] = round(float(ap50_arr[pos]), 6)
                if ap_arr is not None and pos < len(ap_arr):
                    cls_metrics["mAP50-95"] = round(float(ap_arr[pos]), 6)
                if p_arr is not None and pos < len(p_arr):
                    cls_metrics["precision"] = round(float(p_arr[pos]), 6)
                if r_arr is not None and pos < len(r_arr):
                    cls_metrics["recall"] = round(float(r_arr[pos]), 6)
                per_class[cls_name] = cls_metrics
            if per_class:
                extracted["per_class"] = per_class

    return extracted


def train_defects(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    weights_override: Path | None = None,
    data_override: Path | None = None,
    epochs_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | int | None = None,
    name_override: str | None = None,
    lr0_override: float | None = None,
    cos_lr: bool | None = None,
    resume_weights: Path | None = None,
    time_hours: float | None = None,
) -> DefectsTrainSummary:
    """Запускает обучение (или дообучение с `--resume` / `--weights`) `ultralytics.YOLO`."""
    from ultralytics import YOLO

    cfg = load_train_config(config_path)
    model_name = str(weights_override) if weights_override is not None else str(cfg.pop("model"))
    cfg.pop("model", None)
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
    if lr0_override is not None:
        cfg["lr0"] = float(lr0_override)
    if cos_lr is not None:
        cfg["cos_lr"] = bool(cos_lr)

    # Обязательный AMP для RTX 4070 Laptop GPU (8 GB VRAM).
    cfg["amp"] = bool(cfg.get("amp", True))

    if resume_weights is not None:
        if not resume_weights.is_file():
            raise FileNotFoundError(f"Чекпоинт для resume не найден: {resume_weights}")
        logger.info("Возобновление обучения из %s (time=%s ч)", resume_weights, time_hours)
        model = YOLO(str(resume_weights))
        resume_kwargs: dict[str, Any] = {"resume": True}
        if time_hours is not None:
            resume_kwargs["time"] = float(time_hours)
        results = model.train(**resume_kwargs)
    else:
        if time_hours is not None:
            cfg["time"] = float(time_hours)
        logger.info("Старт обучения %s с параметрами: %s", model_name, cfg)
        model = YOLO(model_name)
        results = model.train(**cfg)

    save_dir = Path(
        getattr(
            results,
            "save_dir",
            resume_weights.parent.parent
            if resume_weights is not None
            else Path(cfg.get("project", "runs/detect")) / str(cfg.get("name", "train")),
        )
    )
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        last_weights = save_dir / "weights" / "last.pt"
        if last_weights.is_file():
            best_weights = last_weights

    metrics = _extract_detection_metrics(results)

    # При resume или неполной выдаче результатов прогоняем явную финальную val-оценку best.pt.
    data_yaml_path = Path(str(cfg["data"]))
    if data_yaml_path.is_file() and best_weights.is_file():
        eval_model = YOLO(str(best_weights))
        if resume_weights is not None or not metrics.get("per_class"):
            val_res = eval_model.val(
                data=str(data_yaml_path),
                split="val",
                imgsz=int(cfg.get("imgsz", 640)),
                batch=int(cfg.get("batch", 8)),
                device=cfg.get("device", 0),
                workers=int(cfg.get("workers", 0)),
                plots=False,
            )
            metrics = _extract_detection_metrics(val_res)

        data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
        if isinstance(data_cfg, dict) and "test" in data_cfg:
            test_res = eval_model.val(
                data=str(data_yaml_path),
                split="test",
                imgsz=int(cfg.get("imgsz", 640)),
                batch=int(cfg.get("batch", 8)),
                device=cfg.get("device", 0),
                workers=int(cfg.get("workers", 0)),
                plots=False,
            )
            test_metrics = _extract_detection_metrics(test_res)
            for k, v in test_metrics.items():
                metrics[f"test_{k}"] = v

    summary_payload = {
        "best_weights": str(best_weights),
        "save_dir": str(save_dir),
        "metrics": metrics,
        "hyperparams": cfg,
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "train_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return DefectsTrainSummary(
        best_weights_path=best_weights,
        save_dir=save_dir,
        metrics=metrics,
        hyperparams=cfg,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение YOLOv11m детектора дефектов по YAML.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--time", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    device: str | int | None = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)
    summary = train_defects(
        config_path=args.config,
        weights_override=args.weights,
        data_override=args.data,
        epochs_override=args.epochs,
        batch_override=args.batch,
        device_override=device,
        name_override=args.name,
        lr0_override=args.lr0,
        cos_lr=True if args.cos_lr else None,
        resume_weights=args.resume,
        time_hours=args.time,
    )
    print(f"Best weights: {summary.best_weights_path}")
    print(f"Metrics: {json.dumps(summary.metrics, ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
