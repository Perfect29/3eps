"""Модуль постобработки нормализует выход детекторов и готовит финальные отчёты."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Sequence

from .detectors import Detection


PageMeta = Dict[str, float | int]
DetectionPayload = Dict[str, Any]


def _round_bbox_value(value: float) -> float:
    """Округляет координату/размер bbox до двух знаков."""
    return float(round(value, 2))


def _round_area_value(value: float) -> float:
    """Округляет площадь до трёх знаков."""
    return float(round(value, 3))


def yolo_to_page_coords(det: Dict[str, float], page_meta: PageMeta) -> Dict[str, float]:
    """Пересчитывает bbox из координат модели в систему оригинальной страницы."""

    x, y, w, h = det["x"], det["y"], det["width"], det["height"]
    scale_x = float(page_meta["scale_x"])
    scale_y = float(page_meta["scale_y"])
    pad_x = float(page_meta["pad_x"])
    pad_y = float(page_meta["pad_y"])

    # Корректируем относительно паддинга и делим на scale.
    x_unpadded = (x - pad_x) / scale_x
    y_unpadded = (y - pad_y) / scale_y
    w_unpadded = w / scale_x
    h_unpadded = h / scale_y

    width = float(page_meta["width"])
    height = float(page_meta["height"])

    # Ограничиваем bbox внутри оригинальной страницы.
    x_unpadded = max(0.0, min(float(width), x_unpadded))
    y_unpadded = max(0.0, min(float(height), y_unpadded))
    w_unpadded = max(0.0, min(float(width - x_unpadded), w_unpadded))
    h_unpadded = max(0.0, min(float(height - y_unpadded), h_unpadded))

    area = w_unpadded * h_unpadded

    rounded = {
        "x": _round_bbox_value(x_unpadded),
        "y": _round_bbox_value(y_unpadded),
        "width": _round_bbox_value(w_unpadded),
        "height": _round_bbox_value(h_unpadded),
    }
    rounded["area"] = _round_area_value(area)
    return rounded


def build_page_result(
    page_index: int,
    page_meta: PageMeta,
    detections_per_class: Dict[str, Sequence[DetectionPayload]],
) -> Dict[str, Dict[str, object]]:
    """Формирует итоговую структуру по странице."""

    page_key = f"page_{page_index + 1}"
    annotations: List[Dict[str, Dict[str, object]]] = []
    annotation_ids = itertools.count(1)

    for category, det_list in detections_per_class.items():
        for det in det_list:
            bbox = yolo_to_page_coords(det["bbox"], page_meta)
            annotation_key = f"annotation_{next(annotation_ids)}"
            annotations.append(
                {
                    annotation_key: {
                        "category": category,
                        "bbox": {
                            "x": bbox["x"],
                            "y": bbox["y"],
                            "width": bbox["width"],
                            "height": bbox["height"],
                        },
                        "area": bbox["area"],
                    }
                }
            )

    if not annotations:
        return {}

    return {
        page_key: {
            "annotations": annotations,
            "page_size": {"width": int(page_meta["width"]), "height": int(page_meta["height"])},
        }
    }


class PostProcessor:
    """Применяет эвристики и политики валидации к результатам детекции."""

    def __init__(self, required_labels: Sequence[str] | None = None) -> None:
        self.required_labels = set(required_labels or [])

    def summarize(self, detections: Sequence[Detection]) -> Dict[str, object]:
        """Формирует краткий отчёт по найденным объектам."""

        summary: Dict[str, object] = {
            "total": len(detections),
            "labels": [d.label for d in detections],
            "has_all_required": self.required_labels.issubset({d.label for d in detections}),
        }
        return summary

    def filter_by_label(self, detections: Sequence[Detection], label: str) -> List[Detection]:
        """Возвращает детекции только с указанным типом объекта."""

        return [d for d in detections if d.label == label]

