"""Пакет pipeline объединяет этапы чтения, препроцессинга, детекции и постобработки."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List

from .detectors import (
    DetectorRegistry,
    Detection,
    ModelRegistry,
    get_device,
    run_models_on_batch,
)
from .pdf_reader import PDFReader, filter_pages, is_pdf, load_document_pages
from .postprocess import PostProcessor, build_page_result, yolo_to_page_coords
from .preprocess import PreprocessPipeline, prepare_page_image
from ..config import PipelineConfig
from ..metrics.profiler import Timer, log_throughput

__all__ = [
    "PDFReader",
    "PreprocessPipeline",
    "DetectorRegistry",
    "Detection",
    "PostProcessor",
    "ModelRegistry",
    "get_device",
    "run_models_on_batch",
    "build_page_result",
    "yolo_to_page_coords",
    "process_document",
]

logger = logging.getLogger(__name__)

_MODEL_KEYS = ("signature", "stamp", "qr")
_PIPELINE_CONFIG = PipelineConfig()


def process_document(path: str | Path) -> Dict[str, Dict[str, object]]:
    """Полный цикл обработки документа: чтение, препроцессинг, инференс, постобработка."""

    file_path = Path(path)
    is_pdf_doc = is_pdf(file_path)
    dpi = 300 if is_pdf_doc else 150

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    pages_filtered_count = 0
    doc_start = time.perf_counter()
    total_bytes = file_path.stat().st_size

    with Timer(f"{file_path.name}:total"):
        with Timer(f"{file_path.name}:pdf_to_images"):
            pages = load_document_pages(file_path, dpi=dpi)
            original_count = len(pages)

            if _PIPELINE_CONFIG.page_filter.enabled:
                filtered = filter_pages(pages, config=_PIPELINE_CONFIG.page_filter)
                if not filtered:
                    logger.warning(
                        "%s: heuristic filter dropped all %s pages, reverting to full set",
                        file_path.name,
                        original_count,
                    )
                else:
                    pages = filtered
            pages_filtered_count = len(pages)

        if not pages:
            duration = time.perf_counter() - doc_start
            log_throughput(total_bytes, 0, duration)
            return {file_path.name: {}}

    prepared_batch: List[Dict[str, Any]] = []
    page_metas: List[Dict[str, float | int]] = []
    page_indices: List[int] = []

    for idx, page in enumerate(pages):
        prepared = prepare_page_image(page)
        prepared_batch.append({"tensor": prepared["tensor"]})

        page_meta = {
            "width": int(page["width"]),
            "height": int(page["height"]),
            "scale_x": float(prepared["scale_x"]),
            "scale_y": float(prepared["scale_y"]),
            "pad_x": int(prepared["pad_x"]),
            "pad_y": int(prepared["pad_y"]),
        }
        page_metas.append(page_meta)
        page_indices.append(int(page.get("page_index", idx)))

    with Timer(f"{file_path.name}:inference"):
        batch_predictions = run_models_on_batch(prepared_batch)

    document_result: Dict[str, Dict[str, object]] = {}
    for idx, meta in enumerate(page_metas):
        detections_per_class = {
            key: _get_detections_for_page(batch_predictions, key, idx) for key in _MODEL_KEYS
        }
        page_payload = build_page_result(page_indices[idx], meta, detections_per_class)
        if page_payload:
            document_result.update(page_payload)

    duration = time.perf_counter() - doc_start
    log_throughput(total_bytes, pages_filtered_count, duration)

    if not document_result:
        return {}

    return {file_path.name: document_result}


def _get_detections_for_page(
    predictions: Dict[str, List[List[Dict[str, Any]]]],
    key: str,
    page_index: int,
) -> List[Dict[str, Any]]:
    """Безопасно достаёт детекции по конкретной странице."""

    per_class = predictions.get(key, [])
    if page_index < len(per_class):
        return per_class[page_index]
    return []

