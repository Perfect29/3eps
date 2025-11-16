"""Модуль препроцессинга подготавливает страницы перед подачей в детекторы."""

from __future__ import annotations

from typing import Callable, Iterable, List, Protocol, TypeVar

import numpy as np
import torch
from PIL import Image

T = TypeVar("T")


def prepare_page_image(page: dict, target_size: int = 1024) -> dict[str, object]:
    """Превращает страницу в квадратный тензор с паддингом и масштабами."""

    if "image" not in page:
        raise KeyError("page must contain 'image' key")

    np_image = page["image"]
    if not isinstance(np_image, np.ndarray):
        raise TypeError("page['image'] must be numpy.ndarray")
    if np_image.dtype != np.uint8:
        np_image = np_image.astype(np.uint8)

    if np_image.ndim == 2:
        np_image = np_image[:, :, None]
    if np_image.ndim != 3 or np_image.shape[2] not in (1, 3):
        raise ValueError("page['image'] must have shape (H, W, 1|3)")

    if np_image.shape[2] == 1:
        np_image = np.repeat(np_image, 3, axis=2)

    orig_h, orig_w, _ = np_image.shape
    if target_size <= 0:
        raise ValueError("target_size must be positive")

    scale = min(target_size / orig_h, target_size / orig_w)
    new_h = max(1, int(round(orig_h * scale)))
    new_w = max(1, int(round(orig_w * scale)))

    pil_image = Image.fromarray(np_image, mode="RGB")
    resized = pil_image.resize((new_w, new_h), resample=Image.BILINEAR)
    resized_arr = np.asarray(resized)
    if resized_arr.ndim == 2:
        resized_arr = resized_arr[:, :, None]

    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    pad_right = target_size - new_w - pad_x
    pad_bottom = target_size - new_h - pad_y

    padded = np.pad(
        resized_arr,
        ((pad_y, pad_bottom), (pad_x, pad_right), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    tensor = torch.from_numpy(padded.transpose(2, 0, 1)).float() / 255.0

    return {
        "tensor": tensor,
        "scale_x": new_w / orig_w,
        "scale_y": new_h / orig_h,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }


class Transform(Protocol[T]):
    """Описывает преобразование, применяемое к каждой странице."""

    def __call__(self, item: T) -> T: ...


class PreprocessPipeline:
    """Упорядочивает и выполняет зарегистрированные преобразования."""

    def __init__(self) -> None:
        self._transforms: List[Callable[[T], T]] = []

    def add_transform(self, transform: Transform[T]) -> None:
        """Добавляет пользовательское преобразование."""

        self._transforms.append(transform)

    def run(self, pages: Iterable[T]) -> List[T]:
        """Применяет все преобразования к каждой странице по очереди."""

        processed: List[T] = []
        for page in pages:
            updated = page
            for transform in self._transforms:
                updated = transform(updated)
            processed.append(updated)
        return processed

    def clear(self) -> None:
        """Удаляет все зарегистрированные шаги препроцессинга."""

        self._transforms.clear()

