"""Загрузка папок Google Drive с фильтрацией нужных файлов."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


def download_gdrive_folder(url: str, output_dir: str) -> List[str]:
    """
    Скачивает все файлы из папки Google Drive и возвращает список путей.

    Args:
        url: ссылка на папку Google Drive (поддерживается gdown).
        output_dir: локальный каталог, куда сохранять файлы.
    """

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        import gdown
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise RuntimeError(
            "Для загрузки папок Google Drive требуется пакет gdown. "
            "Установите его: pip install gdown"
        ) from exc

    downloaded_files: Iterable[str] | None = None
    try:
        downloaded_files = gdown.download_folder(
            url=url,
            quiet=False,
            use_cookies=False,
            output=str(output_path),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("gdown download_folder failed: %s. Falling back to local scan.", exc)

    if not downloaded_files:
        logger.info("Scanning %s for eligible files...", output_path)
        return _scan_directory(output_path)

    filtered = [
        str(Path(path).resolve())
        for path in downloaded_files
        if Path(path).suffix.lower() in ALLOWED_EXTENSIONS
    ]
    logger.info("Downloaded %s files from %s", len(filtered), url)
    if not filtered:
        logger.warning("No PDF/PNG/JPG files found in downloaded folder %s.", url)
    return filtered


def _scan_directory(root: Path) -> List[str]:
    """Сканирует каталог и возвращает разрешённые файлы."""

    result: List[str] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
            result.append(str(path.resolve()))
    return result

