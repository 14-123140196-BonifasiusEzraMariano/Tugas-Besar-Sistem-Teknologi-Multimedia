"""Adapter runner untuk fitur Blink Count (MediaPipe Face Landmarker + EAR)."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from ._loader import WORKSPACE_ROOT, load_module_from_path
from .base import BaseFeatureRunner

BLINK_DIR = WORKSPACE_ROOT / "Blink Count"
_eye_mod = load_module_from_path("blink_eye_detector", BLINK_DIR / "eye_detector.py")
_counter_mod = load_module_from_path("blink_counter", BLINK_DIR / "blink_counter.py")

EyeDetector = _eye_mod.EyeDetector
BlinkCounter = _counter_mod.BlinkCounter


def _draw_fps(frame: np.ndarray, fps: float) -> None:
    """Menampilkan angka FPS real-time di pojok kanan atas frame (identik dengan Blink Count/main.py)."""
    _, width = frame.shape[:2]
    color = (0, 255, 0) if fps >= 24.0 else ((0, 215, 255) if fps >= 15.0 else (0, 0, 255))

    box_w, box_h = 125, 38
    x1 = max(10, width - box_w - 10)
    y1 = 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x1 + box_w, y1 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (x1 + 10, y1 + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )


def _resize_keep_aspect(frame: np.ndarray, target_width: int = 640) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= target_width:
        return frame
    scale = target_width / float(width)
    return cv2.resize(frame, (target_width, int(height * scale)))


class BlinkRunner(BaseFeatureRunner):
    """Menjalankan EyeDetector & BlinkCounter dengan mempertahankan parameter & performa asli."""

    feature_id = "blink"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detector: Optional[Any] = None
        self._counter: Optional[Any] = None
        self._start_time: float = 0.0
        self._last_ts_ms: int = -1
        self._show_landmarks: bool = False
        self._face_detected: bool = False
        self._last_fps: float = 0.0

    def start(self) -> None:
        with self._lock:
            if self._detector is not None:
                return
            self._detector = EyeDetector()
            self._counter = BlinkCounter(ear_threshold=0.21, min_closed_frames=1, cooldown_seconds=0.20)
            self._start_time = time.perf_counter()
            self._last_ts_ms = -1
            self._face_detected = False

    def stop(self) -> None:
        with self._lock:
            if self._detector is not None:
                try:
                    self._detector.close()
                finally:
                    self._detector = None
            self._counter = None
            self._face_detected = False

    def process(self, frame: Optional[np.ndarray], fps: float) -> Optional[np.ndarray]:
        if frame is None:
            return None

        work = cv2.flip(frame, 1)
        work = _resize_keep_aspect(work, target_width=640)

        with self._lock:
            if self._detector is None or self._counter is None:
                return work

            timestamp_ms = int((time.perf_counter() - self._start_time) * 1000)
            if timestamp_ms <= self._last_ts_ms:
                timestamp_ms = self._last_ts_ms + 1
            self._last_ts_ms = timestamp_ms

            eyes = self._detector.detect_eyes(work, timestamp_ms)
            if eyes is not None:
                left_eye, right_eye = eyes
                self._counter.update(left_eye, right_eye)
                if self._show_landmarks:
                    self._detector.draw_eyes(work, left_eye, right_eye)
                self._face_detected = True
            else:
                self._face_detected = False

            self._counter.draw_hud(work)
            self._last_fps = fps

        _draw_fps(work, fps)
        return work

    def handle_action(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if action == "reset" and self._counter is not None:
                self._counter.reset()
                return {"ok": True, "message": "Hitungan kedipan di-reset ke 0."}
            if action == "toggle_landmarks":
                self._show_landmarks = not self._show_landmarks
                return {"ok": True, "show_landmarks": self._show_landmarks}
            if action == "set_threshold" and self._counter is not None:
                val = float(payload.get("value", 0.21))
                self._counter.ear_threshold = float(np.clip(val, 0.10, 0.35))
                return {"ok": True, "ear_threshold": self._counter.ear_threshold}
        return {"ok": False, "message": f"Aksi tidak dikenal: {action}"}

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._counter is None:
                return {"feature": self.feature_id, "active": False}
            return {
                "feature": self.feature_id,
                "active": True,
                "fps": round(self._last_fps, 1),
                "blink_count": self._counter.blink_count,
                "ear": round(self._counter.last_ear, 4),
                "eyelid_dist_px": round(self._counter.last_eyelid_dist, 2),
                "ear_threshold": round(self._counter.ear_threshold, 3),
                "is_blinking": self._counter.is_blinking,
                "face_detected": self._face_detected,
                "show_landmarks": self._show_landmarks,
            }

