"""Обертка инференса DINOv2-base для извлечения 768-мерных L2-нормализованных эмбеддингов."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

DINOV2_BASE_DIM = 768
DEFAULT_HUB_REPO = "facebookresearch/dinov2"
DEFAULT_MODEL_NAME = "dinov2_vitb14"
DEFAULT_IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ImageInput = Image.Image | np.ndarray | str | Path


def resolve_device(device: str | None = None) -> torch.device:
    """Определяет устройство инференса (CUDA при наличии GPU, иначе CPU)."""
    if device is not None and device != "auto":
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return resolved
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp_dtype(amp_dtype: str = "auto", device: torch.device | None = None) -> torch.dtype:
    """Выбирает тип данных для AMP на CUDA (`bfloat16` при поддержке, иначе `float16`)."""
    normalized = amp_dtype.lower().strip()
    if normalized in {"fp16", "float16"}:
        return torch.float16
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized == "auto":
        if device is not None and device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Неподдерживаемый amp_dtype='{amp_dtype}'. Ожидается auto, fp16 или bf16.")


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Приводит эмбеддинги к единичной L2-норме (возвращает float32)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm < eps:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / norm).astype(np.float32, copy=False)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms < eps, 1.0, norms)
        normalized = arr / safe_norms
        zero_mask = (norms < eps).squeeze(axis=1)
        if np.any(zero_mask):
            normalized[zero_mask] = 0.0
        return normalized.astype(np.float32, copy=False)
    raise ValueError(f"Ожидался 1D или 2D массив векторов, получено ndim={arr.ndim}.")


def _to_pil_rgb(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim != 3 or arr.shape[2] not in {3, 4}:
            raise ValueError(f"Ожидалось изображение (H, W, 3|4), получено shape={arr.shape}.")
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Неподдерживаемый тип изображения: {type(image)!r}")


def preprocess_image(image: ImageInput, image_size: int = DEFAULT_IMAGE_SIZE) -> torch.Tensor:
    """Конвертирует изображение в нормализованный RGB-тензор формы (3, H, W) без torchvision."""
    pil_rgb = _to_pil_rgb(image)
    resized = pil_rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32))


class DINOv2Embedder:
    """Батчевый экстрактор 768-мерных L2-нормализованных эмбеддингов DINOv2-base."""

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        device: str | None = None,
        use_amp: bool = True,
        amp_dtype: str = "auto",
        batch_size: int = 32,
        image_size: int = DEFAULT_IMAGE_SIZE,
        repo_or_dir: str = DEFAULT_HUB_REPO,
        model_name: str = DEFAULT_MODEL_NAME,
        expected_dim: int = DINOV2_BASE_DIM,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size должен быть положительным целым числом.")
        if image_size <= 0 or image_size % 14 != 0:
            raise ValueError("image_size должен быть положительным и кратным 14 (патч ViT-B/14).")

        self.device: torch.device = resolve_device(device)
        self.use_amp: bool = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype: torch.dtype = resolve_amp_dtype(amp_dtype, self.device)
        self.batch_size: int = batch_size
        self.image_size: int = image_size
        self.repo_or_dir: str = repo_or_dir
        self.model_name: str = model_name
        self.expected_dim: int = expected_dim
        self._model: torch.nn.Module | None = model

        if self._model is not None:
            self._prepare_model(self._model)

    def _prepare_model(self, model: torch.nn.Module) -> torch.nn.Module:
        model.eval()
        model.to(self.device)
        return model

    def load_model(self) -> torch.nn.Module:
        """Лениво загружает DINOv2-base через torch.hub при первом обращении."""
        if self._model is None:
            loaded: Any = torch.hub.load(
                self.repo_or_dir,
                self.model_name,
                verbose=False,
            )
            if not isinstance(loaded, torch.nn.Module):
                raise RuntimeError(
                    f"torch.hub.load('{self.repo_or_dir}', '{self.model_name}') "
                    f"вернул неожиданный объект: {type(loaded)!r}"
                )
            self._model = self._prepare_model(loaded)
        return self._model

    def _autocast_context(self) -> AbstractContextManager[Any]:
        if self.use_amp and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        return nullcontext()

    def _extract_features(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        model = self.load_model()
        outputs = model(batch_tensor)
        if isinstance(outputs, dict):
            if "x_norm_clstoken" in outputs:
                outputs = outputs["x_norm_clstoken"]
            elif "pooler_output" in outputs:
                outputs = outputs["pooler_output"]
            elif "last_hidden_state" in outputs:
                outputs = outputs["last_hidden_state"][:, 0]
            else:
                raise ValueError("Словарь выхода модели не содержит известных ключей эмбеддинга.")
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            outputs = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state"):
            outputs = outputs.last_hidden_state[:, 0]

        if not isinstance(outputs, torch.Tensor):
            raise TypeError(f"Модель вернула неподдерживаемый тип: {type(outputs)!r}")
        if outputs.ndim != 2 or outputs.shape[1] != self.expected_dim:
            raise ValueError(
                f"Неожиданная размерность эмбеддингов: {tuple(outputs.shape)}, "
                f"ожидалось (N, {self.expected_dim})."
            )
        return outputs

    def embed_images(
        self,
        images: Sequence[ImageInput],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Вычисляет матрицу L2-нормализованных эмбеддингов формы (N, 768) батчами."""
        if not images:
            return np.empty((0, self.expected_dim), dtype=np.float32)

        effective_batch = batch_size if batch_size is not None else self.batch_size
        if effective_batch <= 0:
            raise ValueError("batch_size должен быть положительным целым числом.")

        self.load_model()
        chunks: list[np.ndarray] = []

        with torch.inference_mode():
            for start in range(0, len(images), effective_batch):
                batch_items = images[start : start + effective_batch]
                tensors = [
                    preprocess_image(item, image_size=self.image_size) for item in batch_items
                ]
                batch_tensor = torch.stack(tensors, dim=0)
                if self.device.type == "cuda":
                    batch_tensor = batch_tensor.pin_memory().to(self.device, non_blocking=True)
                else:
                    batch_tensor = batch_tensor.to(self.device)

                with self._autocast_context():
                    feats = self._extract_features(batch_tensor)

                feats_np = feats.detach().float().cpu().numpy()
                chunks.append(l2_normalize(feats_np))

        return np.vstack(chunks).astype(np.float32, copy=False)

    def embed_image(self, image: ImageInput) -> np.ndarray:
        """Вычисляет один L2-нормализованный эмбеддинг формы (768,)."""
        vec = self.embed_images([image], batch_size=1)[0]
        return np.asarray(vec, dtype=np.float32)
