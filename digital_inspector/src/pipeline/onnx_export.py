"""Утилиты для экспорта обученных PyTorch YOLO-моделей в ONNX."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def export_to_onnx(pt_path: str | Path, onnx_path: str | Path, img_size: int = 1024) -> Path:
    """
    Грузит YOLO веса *.pt, экспортирует их в ONNX и валидирует через onnxruntime.

    Args:
        pt_path: путь до исходных весов (Ultralytics YOLO).
        onnx_path: целевой файл ONNX.
        img_size: размер квадратного входа (по умолчанию 1024).
    """

    pt_path = Path(pt_path)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading YOLO weights from %s", pt_path)
    yolo_model = YOLO(str(pt_path))
    torch_model = yolo_model.model
    torch_model.eval()

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    logger.info("Exporting to ONNX -> %s", onnx_path)
    torch.onnx.export(
        torch_model,
        dummy_input,
        onnx_path,
        opset_version=13,
        input_names=["images"],
        output_names=["output0"],
        dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
    )

    _validate_onnx(onnx_path, dummy_input.numpy())
    logger.info("ONNX export validated successfully: %s", onnx_path)
    return onnx_path


def _validate_onnx(onnx_path: Path, sample_input: np.ndarray) -> None:
    """Прогоняет один inference через onnxruntime, чтобы убедиться, что граф рабочий."""

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: sample_input.astype(np.float32)})
    if not outputs:
        raise RuntimeError(f"ONNX validation failed for {onnx_path}: empty outputs")


