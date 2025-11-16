"""Модуль чтения PDF отвечает за извлечение страниц и конвертацию в изображения."""

from __future__ import annotations

import logging
from importlib import import_module
from pathlib import Path
from typing import Any, Iterable, List, Sequence, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..config import PageFilterConfig

fitz = None
try:  # pragma: no cover - зависимость подтягивается в рантайме
    fitz = import_module("fitz")
except ImportError:  # pragma: no cover
    fitz = None

logger = logging.getLogger(__name__)


class PageDict(TypedDict):
    """Структура страницы, возвращаемая загрузчиком."""

    page_index: int
    image: NDArray[np.uint8]
    width: int
    height: int


def is_pdf(path: str | Path) -> bool:
    """Проверяет, является ли файл PDF по сигнатуре."""

    file_path = Path(path)
    if not file_path.is_file():
        return False

    try:
        with file_path.open("rb") as fh:
            signature = fh.read(5)
    except OSError:
        return False

    return signature.startswith(b"%PDF-")


def load_document_pages(path: str | Path, dpi: int = 150) -> List[PageDict]:
    """Загружает PDF или изображение и возвращает список страниц."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    if is_pdf(file_path):
        if fitz is None:  # pragma: no cover - зависит от окружения
            raise RuntimeError("Для чтения PDF необходим установленный пакет PyMuPDF (fitz).")
        return _render_pdf_pages(file_path, dpi)

    return [_load_raster_page(file_path)]


def filter_pages(
    pages: List[PageDict],
    *,
    config: PageFilterConfig | None = None,
) -> List[PageDict]:
    """
    Возвращает подмножество страниц, которые потенциально содержат подписи/печати/QR.

    Быстрые эвристики:
    - глобальная доля тёмных пикселей;
    - тёмные области в нижней части страницы;
    - детекция QR на даунскейленной копии через cv2.QRCodeDetector.

    Возвращает только страницы, прошедшие хотя бы одно условие.
    """

    cfg = config or PageFilterConfig()
    if not pages or not cfg.enabled:
        return pages[:]

    filtered: List[PageDict] = []
    skipped = 0
    detector = _get_qr_detector()

    for page in pages:
        image = page.get("image")
        if image is None:
            filtered.append(page)
            continue

        gray = _ensure_gray(image)
        dark_ratio = _dark_pixel_ratio(gray)
        bottom_ratio = _dark_pixel_ratio(gray[int(gray.shape[0] * 0.65) :])
        has_qr = _detect_qr_fast(detector, gray)

        if has_qr or dark_ratio >= cfg.dark_ratio_threshold or bottom_ratio >= cfg.bottom_ratio_threshold:
            filtered.append(page)
            continue

        skipped += 1

    logger.info(
        "Heuristic page filter kept %s/%s pages (skipped %s).",
        len(filtered),
        len(pages),
        skipped,
    )
    return filtered


def _render_pdf_pages(path: Path, dpi: int) -> List[PageDict]:
    """Рендерит PDF-страницы в оттенках серого и возвращает массивы numpy."""

    assert fitz is not None  # для type-checker
    pages: List[PageDict] = []
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)

    with fitz.open(path) as document:
        for page_index, page in enumerate(document):
            pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY, alpha=False)
            np_image = _pixmap_to_array(pix)
            height, width = np_image.shape[:2]
            pages.append(
                {
                    "page_index": page_index,
                    "image": np_image,
                    "width": width,
                    "height": height,
                }
            )

    return pages


def _pixmap_to_array(pix: Any) -> NDArray[np.uint8]:
    """Конвертирует Pixmap в np.ndarray без создания временных файлов."""

    data = np.frombuffer(pix.samples, dtype=np.uint8)
    array = data.reshape(pix.height, pix.stride)
    array = array[:, : pix.width * pix.n]
    array = array.reshape(pix.height, pix.width, pix.n)

    return array


def _load_raster_page(path: Path) -> PageDict:
    """Загружает PNG/JPEG как одиночную страницу."""

    with Image.open(path) as img:
        mode = "RGB" if img.mode not in {"RGB", "L"} else img.mode
        converted = img.convert(mode)
        width, height = converted.size
        np_image = np.asarray(converted)

    if np_image.ndim == 2:
        np_image = np_image[:, :, None]

    return {
        "page_index": 0,
        "image": np_image,
        "width": width,
        "height": height,
    }


_QR_DETECTOR: cv2.QRCodeDetector | None = None


def _ensure_gray(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Гарантирует, что массив приведён к серому каналу в диапазоне [0, 1]."""

    if image.ndim == 3 and image.shape[2] == 3:
        gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[..., 0]
    else:
        gray = image
    return gray.astype(np.float32) / 255.0


def _dark_pixel_ratio(gray: NDArray[np.float32]) -> float:
    """Оценивает долю пикселей ниже эмпирического порога яркости."""

    if gray.size == 0:
        return 0.0
    threshold = 0.25
    return float(np.mean(gray < threshold))


def _get_qr_detector() -> cv2.QRCodeDetector | None:
    """Лениво инициализирует QRCodeDetector."""

    global _QR_DETECTOR
    if _QR_DETECTOR is None:
        try:
            _QR_DETECTOR = cv2.QRCodeDetector()
        except Exception:  # pragma: no cover - OpenCV опционален
            _QR_DETECTOR = None
    return _QR_DETECTOR


def _detect_qr_fast(detector: cv2.QRCodeDetector | None, gray: NDArray[np.float32]) -> bool:
    """Пытается быстро найти QR-код на даунскейленной копии."""

    if detector is None:
        return False

    height, width = gray.shape
    max_dim = max(height, width)
    if max_dim > 512:
        scale = 512 / max_dim
        gray_small = cv2.resize(gray, (int(width * scale), int(height * scale)))
    else:
        gray_small = gray

    gray_uint8 = (np.clip(gray_small, 0.0, 1.0) * 255).astype(np.uint8)
    detect_output = detector.detect(gray_uint8)
    if isinstance(detect_output, tuple):
        retval = detect_output[0]
    else:
        retval = detect_output
    return bool(retval)


class PDFReader:
    """Загружает PDF и выдаёт итерируемую последовательность страниц."""

    def __init__(self, dpi: int = 300) -> None:
        self.dpi = dpi

    def read(self, pdf_path: str | Path) -> Sequence[PageDict]:
        """Читает документ и возвращает сгенерированные страницы."""

        return load_document_pages(pdf_path, dpi=self.dpi)

    def read_many(self, pdf_paths: Iterable[str | Path]) -> List[Sequence[PageDict]]:
        """Удобный помощник для пакетного чтения файлов."""

        return [self.read(pdf_path) for pdf_path in pdf_paths]

