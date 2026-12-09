"""Adapter runner untuk fitur Virtual Glasses (Lucas-Kanade Optical Flow + Deteksi Tepukan)."""

from __future__ import annotations

import threading
from time import monotonic
from queue import Empty
from typing import Any, Dict, Optional

import cv2
import numpy as np
import sounddevice as sd

from ._loader import WORKSPACE_ROOT, load_module_from_path
from .base import BaseFeatureRunner

GLASSES_DIR = WORKSPACE_ROOT / "Virtual Glasses"
_vg = load_module_from_path("virtual_glasses_kacamata_6", GLASSES_DIR / "kacamata_6.py")


class GlassesRunner(BaseFeatureRunner):
    """Menjalankan pelacakan kacamata 3-klik + deteksi tepukan mikrofon di WebLive."""

    feature_id = "glasses"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._variants: Any = None
        self._tracker: Any = None
        self._detector: Any = None
        self._mic: Optional[sd.InputStream] = None
        self._mic_active: bool = False
        self._mic_error: Optional[str] = None

        self._selected: int = 0
        self._total_claps: int = 0
        self._last_clap: float = -10.0
        self._threshold: float = float(_vg.DEFAULT_THRESHOLD)
        self._calibration_frame: Optional[np.ndarray] = None
        self._last_fps: float = 0.0
        self._frame_size: tuple[int, int] = (_vg.CAMERA_WIDTH, _vg.CAMERA_HEIGHT)

    def start(self) -> None:
        with self._lock:
            if self._tracker is not None:
                return

            self._variants = _vg.load_glasses()
            self._tracker = _vg.FaceTracker()
            self._detector = _vg.ClapDetector(self._threshold)
            self._selected = 0
            self._total_claps = 0
            self._last_clap = -10.0
            self._calibration_frame = None
            self._mic = None
            self._mic_active = False
            self._mic_error = None

            try:
                rate = int(sd.query_devices(kind="input")["default_samplerate"])
                self._detector.rate = rate
                self._mic = sd.InputStream(
                    channels=1,
                    dtype="float32",
                    samplerate=rate,
                    blocksize=max(1, rate // _vg.AUDIO_BLOCKS_PER_SECOND),
                    callback=self._detector.listen,
                )
                self._mic.start()
                self._mic_active = True
            except (sd.PortAudioError, ValueError, OSError) as exc:
                self._mic_active = False
                self._mic_error = str(exc)

    def stop(self) -> None:
        with self._lock:
            mic = self._mic
            self._mic = None
            self._mic_active = False
            self._tracker = None
            self._detector = None
            self._calibration_frame = None

        if mic is not None:
            try:
                mic.stop()
            except Exception:
                pass
            try:
                mic.close()
            except Exception:
                pass

    def process(self, frame: Optional[np.ndarray], fps: float) -> Optional[np.ndarray]:
        if frame is None:
            return None

        live = cv2.flip(frame, 1)
        gray = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)

        with self._lock:
            if self._tracker is None or self._detector is None or self._variants is None:
                return live

            self._frame_size = (live.shape[1], live.shape[0])

            if self._tracker.anchors is not None:
                self._calibration_frame = None
                self._tracker.update(gray)

            if self._tracker.anchors is None:
                if not self._tracker.clicks or self._calibration_frame is None:
                    self._calibration_frame = live.copy()
                    self._tracker.display_gray = gray.copy()
                out = self._calibration_frame.copy()
            else:
                out = live.copy()

            while True:
                try:
                    self._detector.events.get_nowait()
                except Empty:
                    break
                self._total_claps += 1
                self._selected = (self._selected + 1) % len(_vg.COLORS)
                self._last_clap = monotonic()

            if self._tracker.anchors is not None:
                _vg.draw_glasses(
                    out,
                    self._variants[self._selected],
                    self._tracker.anchors,
                    self._tracker.neutral_offset,
                )
                tracking_status = "aktif"
            else:
                tracking_status = "kalibrasi"
                _vg.draw_calibration(out, self._tracker)

            now = monotonic()
            _vg.draw_status(
                out,
                self._detector,
                fps,
                tracking_status,
                self._mic_active,
                self._total_claps,
                now - self._last_clap,
            )
            self._last_fps = fps
            return out

    def handle_action(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._tracker is None or self._detector is None:
                return {"ok": False, "message": "Runner belum aktif."}

            if action == "click":
                x = int(round(float(payload.get("x", -1))))
                y = int(round(float(payload.get("y", -1))))
                fw, fh = self._frame_size
                if not (0 <= x < fw and 0 <= y < fh):
                    return {"ok": False, "message": f"Klik di luar area frame ({x}, {y})."}
                self._tracker.on_click(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                return {
                    "ok": True,
                    "clicks_count": len(self._tracker.clicks),
                    "tracking_status": "aktif" if self._tracker.anchors is not None else "kalibrasi",
                    "tracker_message": self._tracker.message,
                }

            if action == "reset":
                self._tracker.reset()
                self._calibration_frame = None
                return {"ok": True, "message": "Kalibrasi di-reset. Silakan klik 3 titik ulang."}

            if action == "cycle_color":
                self._selected = (self._selected + 1) % len(_vg.COLORS)
                return {"ok": True, "color_name": _vg.COLORS[self._selected][0]}

            if action == "set_threshold":
                val = float(np.clip(float(payload.get("value", _vg.DEFAULT_THRESHOLD)), 0.005, 0.200))
                self._threshold = val
                self._detector.threshold = val
                return {"ok": True, "threshold": round(val, 4)}

        return {"ok": False, "message": f"Aksi tidak dikenal: {action}"}

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._tracker is None or self._detector is None:
                return {"feature": self.feature_id, "active": False}

            clicks_len = len(self._tracker.clicks)
            calibrated = self._tracker.anchors is not None
            next_guide = (
                "Selesai — Kacamata aktif mengikuti wajah"
                if calibrated
                else _vg.CLICK_GUIDE[min(clicks_len, len(_vg.CLICK_GUIDE) - 1)]
            )
            return {
                "feature": self.feature_id,
                "active": True,
                "fps": round(self._last_fps, 1),
                "tracking_status": "aktif" if calibrated else "kalibrasi",
                "tracker_message": self._tracker.message,
                "next_guide": next_guide,
                "clicks_count": clicks_len,
                "clicks": [list(pt) for pt in self._tracker.clicks],
                "frame_width": self._frame_size[0],
                "frame_height": self._frame_size[1],
                "color_name": _vg.COLORS[self._selected][0],
                "mic_active": self._mic_active,
                "mic_error": self._mic_error,
                "total_claps": self._total_claps,
                "sound_level": round(float(self._detector.meter), 4),
                "trigger": round(float(self._detector.trigger), 4),
                "threshold": round(float(self._detector.threshold), 4),
                "last_result": self._detector.last_result,
            }

