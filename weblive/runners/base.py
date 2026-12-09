"""Base interface untuk runner fitur WebLive."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import cv2
import numpy as np


class BaseFeatureRunner(ABC):
    """Kontrak standar untuk setiap adapter fitur di WebLive."""

    feature_id: str = "base"

    @abstractmethod
    def start(self) -> None:
        """Inisialisasi model/resource fitur."""

    @abstractmethod
    def stop(self) -> None:
        """Melepas resource fitur dengan aman."""

    @abstractmethod
    def process(self, frame: Optional[np.ndarray], fps: float) -> Optional[np.ndarray]:
        """Memproses satu frame BGR dan mengembalikan frame hasil visualisasi."""

    @abstractmethod
    def handle_action(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Menangani aksi interaktif dari UI web (tombol, slider, klik mouse)."""

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Mengembalikan state & telemetri terbaru untuk frontend."""

    @property
    def uses_webcam(self) -> bool:
        """Apakah fitur saat ini membutuhkan frame dari webcam fisik."""
        return True

    @staticmethod
    def build_status_banner(title: str, subtitle: str, width: int = 640, height: int = 480) -> np.ndarray:
        """Membuat frame informatif saat webcam belum tersedia / sedang inisialisasi."""
        canvas = np.full((height, width, 3), (24, 27, 34), dtype=np.uint8)
        cv2.putText(canvas, title, (28, height // 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (110, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, subtitle, (28, height // 2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (205, 212, 224), 1, cv2.LINE_AA)
        return canvas

