"""Модуль конфигурации описывает пути к моделям и рабочие параметры конвейера."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class ModelPaths:
    """Хранит абсолютные пути до обученных детекторов."""

    signature: Path
    stamp: Path
    qr_code: Path
    signature_onnx: Path
    stamp_onnx: Path
    qr_code_onnx: Path

    @classmethod
    def default(cls, base_dir: Optional[Path] = None) -> "ModelPaths":
        """Строит набор путей, предполагая стандартную структуру digital_inspector."""

        models_dir = (base_dir or PROJECT_ROOT) / "models"
        return cls(
            signature=models_dir / "signature_yolo.pt",
            stamp=models_dir / "stamp.pt",
            qr_code=models_dir / "qr_code_yolo.pt",
            signature_onnx=models_dir / "signature_yolo.onnx",
            stamp_onnx=models_dir / "stamp.onnx",
            qr_code_onnx=models_dir / "qr_code_yolo.onnx",
        )

    def as_dict(self) -> Dict[str, Path]:
        """Возвращает сериализуемый словарь для логирования и API."""

        return {
            "signature": self.signature,
            "stamp": self.stamp,
            "qr_code": self.qr_code,
            "signature_onnx": self.signature_onnx,
            "stamp_onnx": self.stamp_onnx,
            "qr_code_onnx": self.qr_code_onnx,
        }


@dataclass(slots=True)
class PipelineConfig:
    """Глобальные параметры запуска цифрового инспектора."""

    model_paths: ModelPaths = field(default_factory=ModelPaths.default)
    device: str = "cpu"
    confidence_threshold: float = 0.05
    iou_threshold: float = 0.20
    batch_size: int = 4
    page_filter: "PageFilterConfig" = field(default_factory=lambda: PageFilterConfig())

    @classmethod
    def for_testing(cls) -> "PipelineConfig":
        """Упрощённая конфигурация для локальной отладки."""

        return cls(
            device="cpu",
            confidence_threshold=0.1,
            iou_threshold=0.1,
            batch_size=1,
        )


@dataclass(slots=True)
class PageFilterConfig:
    """Настройки эвристического фильтра страниц."""

    enabled: bool = False
    dark_ratio_threshold: float = 0.02
    bottom_ratio_threshold: float = 0.04


USE_ONNX: bool = False

