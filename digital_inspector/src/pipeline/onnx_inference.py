"""ONNX Runtime inference helpers for digital_inspector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torchvision.ops import nms

from ..config import ModelPaths, PipelineConfig

logger = logging.getLogger(__name__)

DetectionPayload = Dict[str, Any]
BatchDetections = Dict[str, List[List[DetectionPayload]]]


class OnnxModelRegistry:
    """Ленивый загрузчик onnxruntime.InferenceSession для YOLO-моделей."""

    _MODEL_ORDER = ("signature", "stamp", "qr")

    def __init__(
        self,
        model_paths: ModelPaths | None = None,
        *,
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        providers: List[str] | None = None,
    ) -> None:
        self.model_paths = model_paths or ModelPaths.default()
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.providers = providers or ["CPUExecutionProvider"]
        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._input_names: Dict[str, str] = {}
        self._input_hw: Dict[str, Optional[tuple[int, int]]] = {}
        self._input_batch_dim: Dict[str, Optional[int]] = {}

    def load_all(self) -> None:
        for name in self._MODEL_ORDER:
            self.get(name)

    def get(self, name: str) -> ort.InferenceSession:
        if name not in self._MODEL_ORDER:
            raise KeyError(f"Unknown ONNX model name: {name}")
        if name not in self._sessions:
            self._sessions[name] = self._create_session(name)
        return self._sessions[name]

    def input_name(self, name: str) -> str:
        self.get(name)
        return self._input_names[name]

    def input_hw(self, name: str) -> Optional[tuple[int, int]]:
        self.get(name)
        return self._input_hw[name]

    def input_batch_dim(self, name: str) -> Optional[int]:
        self.get(name)
        return self._input_batch_dim[name]

    def _create_session(self, name: str) -> ort.InferenceSession:
        path = self._resolve_model_path(name)
        if not path.exists():
            raise FileNotFoundError(path)

        session = ort.InferenceSession(str(path), providers=self.providers)
        self._input_names[name] = session.get_inputs()[0].name
        self._input_hw[name] = _extract_hw(session.get_inputs()[0].shape)
        self._input_batch_dim[name] = _extract_batch_dim(session.get_inputs()[0].shape)
        logger.info("Loaded ONNX model %s from %s", name, path)
        return session

    def _resolve_model_path(self, name: str) -> Path:
        mapping = {
            "signature": self.model_paths.signature_onnx,
            "stamp": self.model_paths.stamp_onnx,
            "qr": self.model_paths.qr_code_onnx,
        }
        return mapping[name]

    def items(self) -> List[tuple[str, ort.InferenceSession]]:
        return [(name, self.get(name)) for name in self._MODEL_ORDER]


_DEFAULT_CONFIG = PipelineConfig()
_ONNX_REGISTRY = OnnxModelRegistry(
    model_paths=_DEFAULT_CONFIG.model_paths,
    confidence_threshold=_DEFAULT_CONFIG.confidence_threshold,
    iou_threshold=_DEFAULT_CONFIG.iou_threshold,
    providers=["CPUExecutionProvider"],
)


def run_onnx_models_on_batch(pages_batch: List[dict]) -> BatchDetections:
    """Запускает набор ONNX моделей по батчу тензоров."""

    batch_size = len(pages_batch)
    results: BatchDetections = {name: [[] for _ in range(batch_size)] for name in OnnxModelRegistry._MODEL_ORDER}

    if batch_size == 0:
        return results

    tensors = [_extract_tensor(page) for page in pages_batch]
    base_batch = torch.stack(tensors, dim=0)
    base_hw = base_batch.shape[2:]

    for name, session in _ONNX_REGISTRY.items():
        input_name = _ONNX_REGISTRY.input_name(name)
        target_hw = _ONNX_REGISTRY.input_hw(name) or base_hw
        prepared_batch = _prepare_batch_tensor(base_batch, target_hw)

        batch_dim = _ONNX_REGISTRY.input_batch_dim(name)
        needs_split = batch_size > 1 and isinstance(batch_dim, int) and batch_dim == 1

        if needs_split:
            raw_outputs_list = []
            for sample in prepared_batch:
                single_input = sample[None, ...]
                output = session.run(None, {input_name: single_input})
                raw_outputs_list.append(output[0])
            raw_output = np.concatenate(raw_outputs_list, axis=0)
        else:
            raw_output = session.run(None, {input_name: prepared_batch})[0]

        if raw_output is None:
            continue

        parsed = _postprocess_predictions(
            raw_output,
            conf_thres=_ONNX_REGISTRY.confidence_threshold,
            iou_thres=_ONNX_REGISTRY.iou_threshold,
        )

        if target_hw != base_hw:
            scale_y = base_hw[0] / target_hw[0]
            scale_x = base_hw[1] / target_hw[1]
            parsed = _scale_detections(parsed, scale_x=scale_x, scale_y=scale_y)

        results[name] = parsed

    return results


def _extract_tensor(page: dict) -> torch.Tensor:
    tensor = page.get("tensor")
    if tensor is None:
        raise KeyError("page dictionary must contain 'tensor'")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("page['tensor'] must be torch.Tensor")
    if tensor.ndim != 3:
        raise ValueError("Expected tensor shape (C, H, W)")
    return tensor


def _postprocess_predictions(
    raw_output: np.ndarray,
    *,
    conf_thres: float,
    iou_thres: float,
) -> List[List[DetectionPayload]]:
    """Конвертирует выход ONNX-модели в набор детекций."""

    if raw_output.ndim != 3:
        raise ValueError("Expected 3D output tensor from ONNX model")

    # Убедимся, что последняя размерность соответствует признакам (xywh + пр.)
    if raw_output.shape[1] <= raw_output.shape[2]:
        pred = np.transpose(raw_output, (0, 2, 1))
    else:
        pred = raw_output

    tensor_pred = torch.from_numpy(pred).float()
    detections: List[List[DetectionPayload]] = []

    for det in tensor_pred:
        if det.size(0) == 0:
            detections.append([])
            continue

        boxes_xywh = det[:, :4]
        objectness = det[:, 4]
        class_scores = det[:, 5:] if det.shape[1] > 5 else None

        if class_scores is not None and class_scores.numel() > 0:
            cls_conf, cls_ids = class_scores.max(1)
            scores = objectness * cls_conf
        else:
            cls_ids = torch.zeros_like(objectness, dtype=torch.long)
            scores = objectness

        mask = scores > conf_thres
        if mask.sum() == 0:
            detections.append([])
            continue

        boxes_xyxy = _xywh2xyxy(boxes_xywh[mask])
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        keep = nms(boxes_xyxy, scores, iou_thres)
        keep = keep[:300]

        page_dets: List[DetectionPayload] = []
        for idx in keep:
            x1, y1, x2, y2 = boxes_xyxy[idx]
            page_dets.append(
                {
                    "score": float(scores[idx]),
                    "bbox": {
                        "x": float(x1),
                        "y": float(y1),
                        "width": float(max(0.0, x2 - x1)),
                        "height": float(max(0.0, y2 - y1)),
                    },
                    "class_id": int(cls_ids[idx]),
                }
            )
        detections.append(page_dets)

    return detections


def _scale_detections(
    detections: List[List[DetectionPayload]],
    *,
    scale_x: float,
    scale_y: float,
) -> List[List[DetectionPayload]]:
    """Масштабирует bbox обратно к размеру батча, если модель работала на другом разрешении."""

    if scale_x == 1.0 and scale_y == 1.0:
        return detections

    for page in detections:
        for det in page:
            bbox = det.get("bbox")
            if not bbox:
                continue
            bbox["x"] *= scale_x
            bbox["width"] *= scale_x
            bbox["y"] *= scale_y
            bbox["height"] *= scale_y
    return detections


def _extract_hw(shape: Any) -> Optional[tuple[int, int]]:
    """Пытается извлечь (H, W) из описания входа ONNX."""

    if not isinstance(shape, (tuple, list)) or len(shape) < 4:
        return None
    h_dim = shape[2]
    w_dim = shape[3]
    if isinstance(h_dim, int) and isinstance(w_dim, int):
        return (h_dim, w_dim)
    return None


def _extract_batch_dim(shape: Any) -> Optional[int]:
    """Возвращает размер batch, если он фиксированный."""

    if not isinstance(shape, (tuple, list)) or not shape:
        return None
    batch_dim = shape[0]
    return batch_dim if isinstance(batch_dim, int) else None


def _xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Конвертирует (cx, cy, w, h) -> (x1, y1, x2, y2)."""

    y = torch.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def _prepare_batch_tensor(base_batch: torch.Tensor, target_hw: tuple[int, int]) -> np.ndarray:
    """Подгоняет батч под размеры входа модели."""

    base_hw = base_batch.shape[2:]
    if target_hw != base_hw:
        resized = F.interpolate(
            base_batch,
            size=target_hw,
            mode="bilinear",
            align_corners=False,
        )
        batch_tensor = resized
    else:
        batch_tensor = base_batch
    return batch_tensor.cpu().numpy().astype(np.float32)


