"""Многопроцессный запуск цифрового инспектора."""

from __future__ import annotations

import json
import logging
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from ..metrics.profiler import Timer, log_throughput
from ..pipeline import process_document

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


def iter_input_files(root: str) -> List[str]:
    """Собирает все подходящие файлы рекурсивно."""

    base = Path(root).expanduser().resolve()
    if not base.exists():
        raise FileNotFoundError(base)

    files = [
        str(path)
        for path in sorted(base.rglob("*"))
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    ]
    logger.info("Discovered %s files under %s", len(files), base)
    return files


def process_file(path: str) -> Dict[str, Dict[str, object]]:
    """
    Обёртка над pipeline.process_document с логированием и обработкой ошибок.

    Возвращает словарь {filename: {...}}.
    """

    file_path = Path(path)
    start = time.perf_counter()
    try:
        result = process_document(str(file_path))
        filtered = {name: payload for name, payload in result.items() if payload}
        duration = time.perf_counter() - start
        logger.info("[worker %s] processed %s in %.2f s", file_path.name, file_path, duration)
        return filtered
    except Exception:  # noqa: BLE001
        duration = time.perf_counter() - start
        logger.exception("Failed to process %s in %.2f s", file_path, duration)
        return {
            file_path.name: {
                "error": traceback.format_exc(),
            }
        }


def run_batch(input_dir: str, output_json: str, num_workers: int = 4) -> None:
    """
    Массовая обработка документов.

    Args:
        input_dir: каталог с входными файлами.
        output_json: путь до итогового JSON-а с результатами.
        num_workers: количество процессов-воркеров.
    """

    files = iter_input_files(input_dir)
    if not files:
        logger.warning("No input files found in %s. Nothing to do.", input_dir)
        return

    total_bytes = sum(Path(path).stat().st_size for path in files)
    results: Dict[str, Dict[str, object]] = {}
    total_pages = 0

    start = time.perf_counter()
    logger.info("Starting batch processing of %s files using %s workers...", len(files), num_workers)

    with Timer("batch:total"):
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_path = {executor.submit(process_file, path): path for path in files}
            for idx, future in enumerate(as_completed(future_to_path), 1):
                path = future_to_path[future]
                file_start = time.perf_counter()
                try:
                    file_result = future.result()
                except Exception:  # noqa: BLE001
                    logger.exception("Process raised exception for %s", path)
                    file_result = {Path(path).name: {"error": traceback.format_exc()}}

                duration = time.perf_counter() - file_start
                results.update(file_result)
                pages_processed = _count_pages(file_result)
                total_pages += pages_processed
                logger.info(
                    "[%s/%s] %s (%.2fs, %s pages)",
                    idx,
                    len(files),
                    Path(path).name,
                    duration,
                    pages_processed,
                )

    duration = time.perf_counter() - start
    log_throughput(total_bytes=total_bytes, total_pages=total_pages, duration_sec=duration)

    output_path = Path(output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    logger.info("Saved batch results to %s", output_path)


def _count_pages(result: Dict[str, Dict[str, object]]) -> int:
    """Подсчитывает количество страниц в результатах process_document."""

    pages = 0
    for payload in result.values():
        if isinstance(payload, dict):
            pages += sum(1 for key in payload.keys() if key.startswith("page_"))
    return pages

