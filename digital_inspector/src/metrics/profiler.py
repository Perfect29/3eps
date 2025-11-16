"""Модуль profiler измеряет время выполнения отдельных секций пайплайна."""

from __future__ import annotations

import contextlib
import logging
import time
from collections import defaultdict
from typing import DefaultDict, Dict, Iterator

logger = logging.getLogger(__name__)


class PipelineProfiler:
    """Контекстный менеджер для измерения длительности этапов обработки."""

    def __init__(self) -> None:
        self._sections: DefaultDict[str, float] = defaultdict(float)

    @contextlib.contextmanager
    def track(self, name: str) -> Iterator[None]:
        """Фиксирует длительность произвольного блока кода."""

        start = time.perf_counter()
        try:
            yield
        finally:
            self._sections[name] += time.perf_counter() - start

    def snapshot(self) -> Dict[str, float]:
        """Возвращает накопленные показатели."""

        return dict(self._sections)


@contextlib.contextmanager
def Timer(name: str) -> Iterator[None]:
    """Логирует время выполнения произвольного блока."""

    start = time.perf_counter()
    try:
        yield
    finally:
        duration = time.perf_counter() - start
        logger.info("%s finished in %.3f sec", name, duration)


def log_throughput(total_bytes: int, total_pages: int, duration_sec: float) -> None:
    """Печатает метрики пропускной способности."""

    if duration_sec <= 0:
        logger.info("Duration <= 0, skipping throughput log.")
        return

    gb_processed = total_bytes / (1024 ** 3)
    gb_per_hour = (gb_processed / duration_sec) * 3600 if total_bytes else 0.0
    pages_per_sec = (total_pages / duration_sec) if total_pages else 0.0
    avg_time_per_doc = duration_sec  # пока считаем один документ за вызов

    logger.info(
        "Throughput: %.3f GB/h | %.2f pages/s | avg doc time %.2f s (pages=%s)",
        gb_per_hour,
        pages_per_sec,
        avg_time_per_doc,
        total_pages,
    )

