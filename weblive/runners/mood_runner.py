"""Adapter runner untuk fitur Expression Emoticon (100% Pengolahan Citra Klasik - Non-DL)."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from ._loader import WORKSPACE_ROOT, load_module_from_path
from .base import BaseFeatureRunner

EMOTICON_DIR = WORKSPACE_ROOT / "expresion emoticon"
_emo_main = load_module_from_path("emoticon_main", EMOTICON_DIR / "main.py", extra_sys_path=EMOTICON_DIR)

MoodDetectionSystem = _emo_main.MoodDetectionSystem
MOOD_LABELS_ID = _emo_main.MOOD_LABELS_ID
OUTPUTS_DIR = _emo_main.OUTPUTS_DIR
generate_synthetic_face = _emo_main.generate_synthetic_face

_EMO_MODES = ("floating", "mask", "corner")
_DEMO_MOODS = ("neutral", "happy", "sad", "angry")


class MoodRunner(BaseFeatureRunner):
    """Menjalankan MoodDetectionSystem dengan kontrol lengkap untuk mode live & demo."""

    feature_id = "mood"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._system: Optional[Any] = None
        self._show_pipeline: bool = False
        self._emo_idx: int = 0
        self._demo_mode: bool = False
        self._demo_start_t: float = 0.0
        self._last_demo_mood: Optional[str] = None
        self._mood_delay: float = 1.5
        self._last_output: Optional[np.ndarray] = None
        self._last_fps: float = 0.0
        self._last_face: Any = None
        self._last_pred: Any = None

    @property
    def uses_webcam(self) -> bool:
        with self._lock:
            return not self._demo_mode

    def start(self) -> None:
        with self._lock:
            if self._system is None:
                self._system = MoodDetectionSystem(inspector_stride=3, mood_change_delay=self._mood_delay)
            self._show_pipeline = False
            self._demo_start_t = time.time()
            self._last_demo_mood = None
            self._last_face = None
            self._last_pred = None
            if not self._demo_mode:
                self._system.classifier.start_calibration()

    def stop(self) -> None:
        with self._lock:
            self._system = None
            self._last_output = None
            self._last_face = None
            self._last_pred = None

    def process(self, frame: Optional[np.ndarray], fps: float) -> Optional[np.ndarray]:
        with self._lock:
            if self._system is None:
                return None

            if self._demo_mode:
                now = time.time()
                cycle_idx = int((now - self._demo_start_t) // 3.0) % len(_DEMO_MOODS)
                gt_mood = _DEMO_MOODS[cycle_idx]
                if gt_mood != self._last_demo_mood:
                    self._system.classifier.reset_temporal()
                    self._last_demo_mood = gt_mood

                work = generate_synthetic_face(gt_mood, width=640, height=480)
                cv2.putText(
                    work,
                    f"Simulasi Ekspresi: {MOOD_LABELS_ID[gt_mood]}",
                    (14, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 240, 160),
                    2,
                    cv2.LINE_AA,
                )
            else:
                if frame is None:
                    return None
                work = cv2.flip(frame, 1)
                if work.shape[1] != 640:
                    scale = 640.0 / work.shape[1]
                    work = cv2.resize(work, (640, int(work.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)

            view, face, _, pred = self._system.process_frame(
                work,
                use_temporal=True,
                show_pipeline=False,
                emoticon_mode=_EMO_MODES[self._emo_idx],
                fps=fps,
            )
            output = view.copy()
            self._last_output = output
            self._last_fps = fps
            self._last_face = face
            self._last_pred = pred
            return output

    def handle_action(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._system is None:
                return {"ok": False, "message": "Runner belum aktif."}

            if action == "calibrate":
                self._system.classifier.start_calibration()
                return {"ok": True, "message": "Kalibrasi wajah NETRAL dimulai (20 frame)."}

            if action == "reset":
                self._system.classifier.reset_calibration()
                return {"ok": True, "message": "Kalibrasi di-reset ke baseline default."}

            if action == "cycle_emoticon":
                self._emo_idx = (self._emo_idx + 1) % len(_EMO_MODES)
                return {"ok": True, "emoticon_mode": _EMO_MODES[self._emo_idx]}

            if action == "toggle_demo":
                self._demo_mode = not self._demo_mode
                self._demo_start_t = time.time()
                self._last_demo_mood = None
                self._system.classifier.reset_temporal()
                if not self._demo_mode:
                    self._system.classifier.start_calibration()
                else:
                    self._system.classifier.reset_calibration()
                return {"ok": True, "demo_mode": self._demo_mode}

            if action == "set_mood_delay":
                val = float(np.clip(float(payload.get("value", 1.5)), 0.0, 5.0))
                self._mood_delay = val
                self._system.classifier.mood_change_delay = val
                return {"ok": True, "mood_delay": val}

            if action == "screenshot":
                if self._last_output is None:
                    return {"ok": False, "message": "Belum ada frame untuk disimpan."}
                OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                prefix = "demo" if self._demo_mode else "weblive"
                fname = f"{prefix}_{int(time.time())}.png"
                out_path = OUTPUTS_DIR / fname
                cv2.imwrite(str(out_path), self._last_output)
                return {
                    "ok": True,
                    "filename": fname,
                    "url": f"/api/mood/screenshots/{fname}",
                    "message": f"Screenshot disimpan: {fname}",
                }

        return {"ok": False, "message": f"Aksi tidak dikenal: {action}"}

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._system is None:
                return {"feature": self.feature_id, "active": False}

            pred = self._last_pred
            face = self._last_face
            return {
                "feature": self.feature_id,
                "active": True,
                "fps": round(self._last_fps, 1),
                "demo_mode": self._demo_mode,
                "show_pipeline": False,
                "emoticon_mode": _EMO_MODES[self._emo_idx],
                "mood_delay": round(self._mood_delay, 2),
                "calibrating": self._system.classifier.is_calibrating,
                "calibrated": self._system.classifier.is_calibrated,
                "calib_progress": round(self._system.classifier.calibration_progress, 3),
                "face_detected": face is not None,
                "distance_confidence": round(face.distance_confidence, 3) if face is not None else 0.0,
                "distance_status": face.distance_status if face is not None else "-",
                "mood": pred.mood if pred is not None else "neutral",
                "mood_label": MOOD_LABELS_ID.get(pred.mood, "NETRAL") if pred is not None else "-",
                "confidence": round(pred.confidence, 3) if pred is not None else 0.0,
                "scores": {k: round(float(v), 3) for k, v in pred.scores.items()} if pred is not None else {},
                "pending_mood": pred.pending_mood if pred is not None else None,
                "transition_progress": round(pred.transition_progress, 3) if pred is not None else 0.0,
            }