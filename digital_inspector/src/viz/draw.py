"""Модуль draw строит графические примитивы поверх исходных изображений."""

from __future__ import annotations

from typing import Sequence

from ..pipeline.detectors import Detection


class OverlayDrawer:
    """Управляет цветовой схемой и нанесением боксов."""

    def __init__(self, palette: Sequence[str] | None = None) -> None:
        self.palette = list(palette or ["#ff5252", "#40c057", "#1c7ed6"])

    def draw(self, image: object, detections: Sequence[Detection]) -> object:
        """Возвращает изображение с наложенными детекциями (пока без реальной отрисовки)."""

        # TODO: подключить pillow/opencv для отрисовки.
        return image


