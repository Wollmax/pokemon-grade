"""CLI-скрипт обучения LightGBM-агрегатора грейдов (QWK / ±1 acc) по YAML-конфигу."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score, log_loss

from ml.data.build_aggregator_dataset import (
    AGGREGATOR_FEATURE_NAMES,
    GRADE_LABELS,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("ml/configs/grade_aggregator_lgbm.yaml")
_GRADE_VALUES = np.asarray([float(lbl) for lbl in GRADE_LABELS], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class AggregatorTrainSummary:
    """Сводка обучения и оценки LightGBM-агрегатора грейдов."""

    model_txt_path: Path
    save_dir: Path
    data_source: str
    metrics: dict[str, Any]
    hyperparams: dict[str, Any]


def load_aggregator_config(config_path: Path) -> dict[str, Any]:
    """Загружает и валидирует YAML-конфиг обучения агрегатора."""
    if not config_path.is_file():
        raise FileNotFoundError(f"YAML-конфиг не найден: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Ожидался словарь в YAML-конфиге {config_path}")
    if "data_dir" not in raw or "output_dir" not in raw:
        raise ValueError("В конфиге обучения обязательны поля 'data_dir' и 'output_dir'.")
    return dict(raw)


def evaluate_grade_predictions(
    y_true_grade: NDArray[np.float64],
    probs: NDArray[np.float64],
) -> dict[str, float]:
    """Вычисляет QWK, ±1 accuracy, exact accuracy, MAE и log_loss."""
    if len(y_true_grade) == 0:
        return {}

    probs_norm = np.clip(probs, 1e-12, 1.0)
    probs_norm = probs_norm / np.sum(probs_norm, axis=1, keepdims=True)
    expected_grade = probs_norm @ _GRADE_VALUES

    y_true_int = np.clip(np.rint(y_true_grade), 1, 10).astype(np.int64)
    y_pred_int = np.clip(np.rint(expected_grade), 1, 10).astype(np.int64)
    y_true_cls = np.asarray([10 - g for g in y_true_int], dtype=np.int64)

    qwk = float(
        cohen_kappa_score(
            y_true_int,
            y_pred_int,
            labels=list(range(1, 11)),
            weights="quadratic",
        )
    )
    if np.isnan(qwk):
        qwk = 0.0

    within_1 = float(np.mean(np.abs(y_true_grade - expected_grade) <= 1.0))
    exact_acc = float(np.mean(y_true_int == y_pred_int))
    mae = float(np.mean(np.abs(y_true_grade - expected_grade)))
    ll = float(log_loss(y_true_cls, probs_norm, labels=list(range(10))))

    return {
        "qwk": round(qwk, 6),
        "within_1_acc": round(within_1, 6),
        "exact_acc": round(exact_acc, 6),
        "mae": round(mae, 6),
        "multi_logloss": round(ll, 6),
        "samples": int(len(y_true_grade)),
    }


def _load_split_xy(
    parquet_path: Path,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64]]:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Файл выборки не найден: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    if df.empty:
        return (
            np.empty((0, len(AGGREGATOR_FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    x = df[list(AGGREGATOR_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y_cls = df["target_class"].to_numpy(dtype=np.int64)
    y_grade = df["ground_truth_grade"].to_numpy(dtype=np.float64)
    return x, y_cls, y_grade


def train_aggregator(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    data_dir_override: Path | None = None,
    output_dir_override: Path | None = None,
) -> AggregatorTrainSummary:
    """Обучает LightGBM-модель предсказания распределения вероятностей грейдов 1..10."""
    cfg = load_aggregator_config(config_path)
    data_dir = Path(data_dir_override or cfg.pop("data_dir"))
    cfg.pop("data_dir", None)
    output_dir = Path(output_dir_override or cfg.pop("output_dir"))
    cfg.pop("output_dir", None)

    num_boost_round = int(cfg.pop("num_boost_round", 600))
    early_stopping_rounds = int(cfg.pop("early_stopping_rounds", 40))

    summary_file = data_dir / "dataset_summary.json"
    data_source = "unknown"
    if summary_file.is_file():
        summary_meta = json.loads(summary_file.read_text(encoding="utf-8"))
        data_source = str(summary_meta.get("data_source", "unknown"))

    x_train, y_train_cls, _ = _load_split_xy(data_dir / "train.parquet")
    x_val, y_val_cls, y_val_grade = _load_split_xy(data_dir / "val.parquet")
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError(f"train.parquet или val.parquet пусты в {data_dir}")

    test_path = data_dir / "test.parquet"
    x_test, _, y_test_grade = (
        _load_split_xy(test_path)
        if test_path.is_file()
        else (
            np.empty((0, len(AGGREGATOR_FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    )

    lgb_params: dict[str, Any] = {
        "objective": str(cfg.get("objective", "multiclass")),
        "num_class": int(cfg.get("num_class", 10)),
        "metric": str(cfg.get("metric", "multi_logloss")),
        "learning_rate": float(cfg.get("learning_rate", 0.04)),
        "num_leaves": int(cfg.get("num_leaves", 31)),
        "max_depth": int(cfg.get("max_depth", 6)),
        "min_data_in_leaf": int(cfg.get("min_data_in_leaf", 20)),
        "feature_fraction": float(cfg.get("feature_fraction", 0.85)),
        "bagging_fraction": float(cfg.get("bagging_fraction", 0.85)),
        "bagging_freq": int(cfg.get("bagging_freq", 1)),
        "lambda_l1": float(cfg.get("lambda_l1", 0.1)),
        "lambda_l2": float(cfg.get("lambda_l2", 1.0)),
        "seed": int(cfg.get("seed", 42)),
        "n_jobs": int(cfg.get("n_jobs", 4)),
        "verbose": int(cfg.get("verbose", -1)),
    }

    train_set = lgb.Dataset(
        x_train,
        label=y_train_cls,
        feature_name=list(AGGREGATOR_FEATURE_NAMES),
    )
    val_set = lgb.Dataset(
        x_val,
        label=y_val_cls,
        reference=train_set,
        feature_name=list(AGGREGATOR_FEATURE_NAMES),
    )

    callbacks = [lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
    booster = lgb.train(
        lgb_params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        callbacks=callbacks,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_txt_path = output_dir / "grade_aggregator.txt"
    booster.save_model(str(model_txt_path), num_iteration=booster.best_iteration)

    val_probs = np.asarray(
        booster.predict(x_val, num_iteration=booster.best_iteration),
        dtype=np.float64,
    )
    val_metrics = evaluate_grade_predictions(y_val_grade, val_probs)
    metrics: dict[str, Any] = {
        "data_source": data_source,
        "best_iteration": int(booster.best_iteration or booster.current_iteration()),
        **val_metrics,
    }

    if len(x_test) > 0:
        test_probs = np.asarray(
            booster.predict(x_test, num_iteration=booster.best_iteration),
            dtype=np.float64,
        )
        test_metrics = evaluate_grade_predictions(y_test_grade, test_probs)
        for k, v in test_metrics.items():
            metrics[f"test_{k}"] = v

    importances = dict(
        sorted(
            zip(
                AGGREGATOR_FEATURE_NAMES,
                (int(v) for v in booster.feature_importance(importance_type="gain")),
                strict=True,
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:10]
    )
    metrics["top_features_gain"] = importances

    hyperparams = {
        **lgb_params,
        "num_boost_round": num_boost_round,
        "early_stopping_rounds": early_stopping_rounds,
    }
    summary_payload = {
        "model_txt": str(model_txt_path),
        "save_dir": str(output_dir),
        "data_source": data_source,
        "metrics": metrics,
        "hyperparams": hyperparams,
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return AggregatorTrainSummary(
        model_txt_path=model_txt_path,
        save_dir=output_dir,
        data_source=data_source,
        metrics=metrics,
        hyperparams=hyperparams,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение LightGBM-агрегатора грейдов по YAML.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    summary = train_aggregator(
        config_path=args.config,
        data_dir_override=args.data_dir,
        output_dir_override=args.output_dir,
    )
    print(f"Saved LightGBM model: {summary.model_txt_path} (data_source={summary.data_source})")
    print(f"Metrics: {json.dumps(summary.metrics, ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
