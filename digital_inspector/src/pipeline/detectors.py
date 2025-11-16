"""Модуль детекторов инкапсулирует работу с YOLO-моделями подписи, штампа и QR."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence

import torch
from torch import nn

from ..config import ModelPaths, PipelineConfig, USE_ONNX

try:  # pragma: no cover - тяжёлая зависимость подключается по требованию
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None

if USE_ONNX:
    from .onnx_inference import OnnxModelRegistry, run_onnx_models_on_batch

# TODO: добавить экспорт весов в ONNX / TensorRT.
# TODO: включить mixed precision (torch.cuda.amp) при доступных устройствах.
# TODO: поддержать динамический batch_size на уровне конвейера.

DetectionPayload = Dict[str, Any]
BatchDetections = Dict[str, List[List[DetectionPayload]]]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Detection:
    """Результат работы детектора."""

    label: str
    score: float
    bbox: tuple[int, int, int, int]


class Detector(Protocol):
    """Единый интерфейс для различных детекторов."""

    name: str

    def detect(self, image: object) -> Sequence[Detection]: ...


class YoloDetector:
    """Базовая реализация для загрузки весов и инференса (заглушка)."""

    def __init__(self, name: str, model_path: Path, confidence: float = 0.5) -> None:
        self.name = name
        self.model_path = model_path
        self.confidence = confidence

    def detect(self, image: object) -> Sequence[Detection]:
        """Возвращает фиктивные детекции до интеграции с реальными весами."""

        # TODO: интегрировать реальную модель и предобработку входных данных.
        return []


class DetectorRegistry:
    """Управляет набором детекторов и их вызовами."""

    def __init__(self) -> None:
        self._detectors: Dict[str, Detector] = {}

    def register(self, detector: Detector) -> None:
        """Добавляет новый детектор в реестр."""

        self._detectors[detector.name] = detector

    def detect(self, image: object) -> List[Detection]:
        """Запускает все зарегистрированные детекторы и агрегирует результаты."""

        results: List[Detection] = []
        for detector in self._detectors.values():
            results.extend(detector.detect(image))
        return results

    def names(self) -> List[str]:
        """Возвращает список доступных детекторов."""

        return list(self._detectors.keys())


def get_device() -> torch.device:
    """Возвращает prefered torch.device."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ModelRegistry:
    """Ленивое хранилище torch-моделей YOLO для различных задач."""

    _MODEL_ORDER = ("signature", "stamp", "qr")

    def __init__(self, model_paths: ModelPaths | None = None, device: torch.device | None = None) -> None:
        self.model_paths = model_paths or ModelPaths.default()
        self.device = device or get_device()
        self._device_str = str(self.device)
        self._models: Dict[str, Any] = {}

    def load_all(self) -> None:
        """Грузит все модели на устройство, если ещё не загружены."""

        for name in self._MODEL_ORDER:
            self.get(name)

    @property
    def device_str(self) -> str:
        """Строковое представление устройства (используется ultralytics)."""

        return self._device_str

    def get(self, name: str) -> Any:
        """Возвращает модель по ключу, лениво подгружая её при необходимости."""

        if name not in self._MODEL_ORDER:
            raise KeyError(f"Unknown model name: {name}")

        if name not in self._models:
            self._models[name] = self._load_model(name)
        return self._models[name]

    def _load_model(self, name: str) -> Any:
        """Читает веса с диска и приводит модуль к eval-состоянию."""

        path = self._resolve_model_path(name)
        if not path.exists():
            raise FileNotFoundError(path)

        last_error: Exception | None = None
        loaders = []
        if YOLO is not None:
            loaders.append(_load_ultralytics)
        loaders.extend((_load_torchscript, _load_pickled))

        for loader in loaders:
            try:
                model = loader(path, self.device)
                if hasattr(model, "eval"):
                    model.eval()
                return model
            except Exception as exc:  # noqa: BLE001 - логируем и пробуем следующий метод
                last_error = exc
                logger.warning("Не удалось загрузить модель %s через %s: %s", name, loader.__name__, exc)

        logger.warning(
            "Падает загрузка весов модели %s (%s). Используем заглушку для smoke-тестов.",
            name,
            path,
        )
        return _create_dummy_model(name)

    def _resolve_model_path(self, name: str) -> Path:
        """Сопоставляет условное имя модели и её путь на диске."""

        mapping = {
            "signature": self.model_paths.signature,
            "stamp": self.model_paths.stamp,
            "qr": self.model_paths.qr_code,
        }
        return mapping[name]

    def items(self) -> List[tuple[str, Any]]:
        """Возвращает пары (имя, модель), гарантируя их загрузку."""

        return [(name, self.get(name)) for name in self._MODEL_ORDER]


def _load_torchscript(path: Path, device: torch.device) -> nn.Module:
    """Пробует загрузить модель как TorchScript."""

    return torch.jit.load(path, map_location=device)


def _load_pickled(path: Path, device: torch.device) -> nn.Module:
    """Пробует загрузить pickled nn.Module."""

    model = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(model, nn.Module):
        raise TypeError(f"Объект {path} не является torch.nn.Module")
    return model


def _load_ultralytics(path: Path, device: torch.device) -> Any:
    """Загружает весовой файл с помощью ultralytics.YOLO."""

    if YOLO is None:  # pragma: no cover
        raise RuntimeError("Ultralytics не установлен в окружении")

    model = YOLO(str(path))
    model.to(device)
    return model


def _create_dummy_model(name: str) -> nn.Module:
    """Создаёт простую заглушку модели для smokе-тестов."""

    class _Dummy(nn.Module):
        def forward(self, batch: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            return torch.empty((batch.shape[0], 0), device=batch.device)

    dummy = _Dummy()
    dummy.eval()
    return dummy


def _forward_model(model: Any, batch_tensor: torch.Tensor, *, device_str: str) -> Any:
    """Прокидывает батч через модель, учитывая объекты ultralytics."""

    if YOLO is not None and isinstance(model, YOLO):
        return model(
            batch_tensor,
            stream=False,
            verbose=False,
            device=device_str,
        )

    return model(batch_tensor)


_PIPELINE_CONFIG = PipelineConfig()
_MODEL_REGISTRY = ModelRegistry() if not USE_ONNX else None


def run_models_on_batch(pages_batch: List[dict]) -> BatchDetections:
    """Запускает все модели на батче страниц и возвращает детекции по задачам."""

    if USE_ONNX:
        return run_onnx_models_on_batch(pages_batch)
    return _run_torch_models_on_batch(pages_batch)


def _run_torch_models_on_batch(pages_batch: List[dict]) -> BatchDetections:
    batch_size = len(pages_batch)
    results: BatchDetections = {name: [[] for _ in range(batch_size)] for name in ModelRegistry._MODEL_ORDER}

    if batch_size == 0:
        return results

    tensors = [_extract_tensor(page) for page in pages_batch]
    assert _MODEL_REGISTRY is not None
    batch_tensor = torch.stack(tensors, dim=0).to(_MODEL_REGISTRY.device)

    with torch.no_grad():
        for name, model in _MODEL_REGISTRY.items():
            raw_predictions = _forward_model(model, batch_tensor, device_str=_MODEL_REGISTRY.device_str)
            results[name] = _parse_predictions(raw_predictions, batch_size, label=name)

    return results


def _extract_tensor(page: dict) -> torch.Tensor:
    """Достаёт тензор из структуры страницы, проверяя типы."""

    if "tensor" not in page:
        raise KeyError("page dictionary must contain 'tensor' entry")

    tensor = page["tensor"]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("page['tensor'] must be torch.Tensor")
    if tensor.ndim != 3:
        raise ValueError("Expected tensor shape (C, H, W)")
    return tensor


def _parse_predictions(raw_output: Any, batch_size: int, *, label: str) -> List[List[DetectionPayload]]:
    """Конвертирует выход модели в список детекций по каждой странице."""

    parsed: List[List[DetectionPayload]] = [[] for _ in range(batch_size)]

    if not raw_output:
        return parsed

    if isinstance(raw_output, list) and hasattr(raw_output[0], "boxes"):
        for page_idx, result in enumerate(raw_output):
            if page_idx >= batch_size:
                break
            boxes = getattr(result, "boxes", None)
            if boxes is None or boxes.xyxy is None or boxes.conf is None:
                continue
            xyxy = boxes.xyxy.detach().cpu().tolist()
            conf = boxes.conf.detach().cpu().tolist()
            for coords, score in zip(xyxy, conf):
                x1, y1, x2, y2 = coords
                if float(score) < _PIPELINE_CONFIG.confidence_threshold:
                    continue
                parsed[page_idx].append(
                    {
                        "score": float(score),
                        "bbox": {
                            "x": float(x1),
                            "y": float(y1),
                            "width": float(max(0.0, x2 - x1)),
                            "height": float(max(0.0, y2 - y1)),
                        },
                    }
                )
        return parsed

    return parsed

