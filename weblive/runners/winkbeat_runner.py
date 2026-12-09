"""Adapter runner gabungan WinkBeat: Auto-Landmark Virtual Glasses + Expression Mood + Blink Count."""

from __future__ import annotations

import math
import threading
import time
from queue import Empty
from time import monotonic
from typing import Any, Dict, Optional

import cv2
import numpy as np
import sounddevice as sd

from ._loader import WORKSPACE_ROOT, load_module_from_path
from .base import BaseFeatureRunner

BLINK_DIR = WORKSPACE_ROOT / "Blink Count"
EMOTICON_DIR = WORKSPACE_ROOT / "expresion emoticon"
GLASSES_DIR = WORKSPACE_ROOT / "Virtual Glasses"
GLASSES_PNG_PATH = GLASSES_DIR / "glasses_PNG54351.png"

_eye_mod = load_module_from_path("blink_eye_detector", BLINK_DIR / "eye_detector.py")
_counter_mod = load_module_from_path("blink_counter", BLINK_DIR / "blink_counter.py")
_emo_main = load_module_from_path("emoticon_main", EMOTICON_DIR / "main.py", extra_sys_path=EMOTICON_DIR)
_vg = load_module_from_path("virtual_glasses_kacamata_6", GLASSES_DIR / "kacamata_6.py")

EyeDetector = _eye_mod.EyeDetector
BlinkCounter = _counter_mod.BlinkCounter
MoodDetectionSystem = _emo_main.MoodDetectionSystem
MOOD_LABELS_ID = _emo_main.MOOD_LABELS_ID
OUTPUTS_DIR = _emo_main.OUTPUTS_DIR

_EMO_MODES = ("floating", "mask", "corner")


def _load_glasses_variants() -> list[np.ndarray]:
    """Memuat glasses_PNG54351.png, memotong bagian gagang penyangga, dan membuat varian warna."""
    raw = cv2.imread(str(GLASSES_PNG_PATH), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raw = np.zeros((120, 320, 4), dtype=np.uint8)
        cv2.rectangle(raw, (15, 20), (135, 100), (255, 255, 255, 230), 10)
        cv2.rectangle(raw, (185, 20), (305, 100), (255, 255, 255, 230), 10)
        cv2.line(raw, (135, 50), (185, 50), (255, 255, 255, 230), 10)

    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
    elif raw.shape[2] == 3:
        alpha = np.full((raw.shape[0], raw.shape[1], 1), 255, dtype=np.uint8)
        raw = np.concatenate([raw, alpha], axis=2)

    # Potong margin transparan luar terlebih dahulu
    alpha_ch = raw[:, :, 3]
    ys, xs = np.where(alpha_ch > 10)
    if len(xs) > 0 and len(ys) > 0:
        raw = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    # Potong 38% bagian atas (area tangkai/penyangga kiri & kanan) agar tersisa bingkai tampak depan saja
    h_raw = raw.shape[0]
    crop_top = int(h_raw * 0.38)
    if h_raw - crop_top > 20:
        raw = raw[crop_top:, :, :]
        # Rapikan ulang margin horizontal setelah tangkai dipotong
        ys2, xs2 = np.where(raw[:, :, 3] > 10)
        if len(xs2) > 0 and len(ys2) > 0:
            raw = raw[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1]

    variants: list[np.ndarray] = []
    colors = getattr(_vg, "COLORS", [("Original", None)])
    for idx, item in enumerate(colors):
        bgr_color = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else None
        if idx == 0 or bgr_color is None:
            variants.append(raw.copy())
        else:
            tinted = raw.copy()
            gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            norm = np.clip(0.35 + 0.65 * gray, 0.0, 1.0)
            for c in range(3):
                tinted[:, :, c] = np.clip(norm * float(bgr_color[c]), 0, 255).astype(np.uint8)
            variants.append(tinted)

    return variants


def _draw_fps(frame: np.ndarray, fps: float) -> None:
    """Menampilkan indikator FPS real-time di pojok kanan atas frame."""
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


def _overlay_glasses_from_eyes(
    frame: np.ndarray,
    glasses_bgra: np.ndarray,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
) -> None:
    """Menempelkan bingkai depan kacamata RGBA pada wajah berdasarkan koordinat landmark kedua mata."""
    left_center = np.mean(left_eye, axis=0)
    right_center = np.mean(right_eye, axis=0)

    if left_center[0] > right_center[0]:
        left_center, right_center = right_center, left_center

    dx = float(right_center[0] - left_center[0])
    dy = float(right_center[1] - left_center[1])
    eye_dist = math.hypot(dx, dy)
    if eye_dist < 12.0:
        return

    target_w = max(48, int(eye_dist * 2.05))
    aspect = glasses_bgra.shape[0] / float(glasses_bgra.shape[1])
    target_h = max(18, int(target_w * aspect))
    angle_deg = -math.degrees(math.atan2(dy, dx))

    resized = cv2.resize(glasses_bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)

    diag = int(math.ceil(math.hypot(target_w, target_h))) + 8
    canvas = np.zeros((diag, diag, 4), dtype=np.uint8)
    ox = (diag - target_w) // 2
    oy = (diag - target_h) // 2
    canvas[oy : oy + target_h, ox : ox + target_w] = resized

    rot_mat = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        canvas,
        rot_mat,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    cx = int((left_center[0] + right_center[0]) * 0.5)
    cy = int((left_center[1] + right_center[1]) * 0.5 + eye_dist * 0.04)

    x1 = cx - diag // 2
    y1 = cy - diag // 2
    x2 = x1 + diag
    y2 = y1 + diag

    fh, fw = frame.shape[:2]
    ix1, iy1 = max(0, x1), max(0, y1)
    ix2, iy2 = min(fw, x2), min(fh, y2)
    if ix1 >= ix2 or iy1 >= iy2:
        return

    gx1, gy1 = ix1 - x1, iy1 - y1
    gx2, gy2 = gx1 + (ix2 - ix1), gy1 + (iy2 - iy1)

    crop_rgba = rotated[gy1:gy2, gx1:gx2]
    alpha = (crop_rgba[:, :, 3:4].astype(np.float32)) / 255.0
    fg_bgr = crop_rgba[:, :, :3].astype(np.float32)
    bg_bgr = frame[iy1:iy2, ix1:ix2].astype(np.float32)

    blended = alpha * fg_bgr + (1.0 - alpha) * bg_bgr
    frame[iy1:iy2, ix1:ix2] = blended.astype(np.uint8)


class WinkBeatRunner(BaseFeatureRunner):
    """Menjalankan Virtual Glasses (Auto-Landmark), Expression Mood, dan Blink Count dalam 1 kamera."""

    feature_id = "winkbeat"

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # Komponen Blink Count & Facial Landmarks
        self._eye_detector: Optional[Any] = None
        self._blink_counter: Optional[Any] = None
        self._start_time: float = 0.0
        self._last_ts_ms: int = -1
        self._show_landmarks: bool = False
        self._face_detected: bool = False

        # Komponen Expression Mood
        self._mood_system: Optional[Any] = None
        self._emo_idx: int = 0
        self._mood_delay: float = 1.5
        self._last_face: Any = None
        self._last_pred: Any = None

        # Komponen Virtual Glasses + Audio Beat
        self._variants: list[np.ndarray] = []
        self._clap_detector: Optional[Any] = None
        self._mic: Optional[sd.InputStream] = None
        self._mic_active: bool = False
        self._mic_error: Optional[str] = None
        self._selected_color: int = 0
        self._total_claps: int = 0
        self._last_clap: float = -10.0
        self._clap_threshold: float = float(_vg.DEFAULT_THRESHOLD)

        self._last_output: Optional[np.ndarray] = None
        self._last_fps: float = 0.0

    def start(self) -> None:
        with self._lock:
            if self._eye_detector is None:
                self._eye_detector = EyeDetector()
                self._blink_counter = BlinkCounter(ear_threshold=0.21, min_closed_frames=1, cooldown_seconds=0.20)
                self._start_time = time.perf_counter()
                self._last_ts_ms = -1
                self._face_detected = False

            if self._mood_system is None:
                self._mood_system = MoodDetectionSystem(inspector_stride=3, mood_change_delay=self._mood_delay)
            self._mood_system.classifier.start_calibration()
            self._last_face = None
            self._last_pred = None

            if not self._variants:
                self._variants = _load_glasses_variants()

            if self._clap_detector is None:
                self._clap_detector = _vg.ClapDetector(self._clap_threshold)
                self._selected_color = 0
                self._total_claps = 0
                self._last_clap = -10.0
                self._mic = None
                self._mic_active = False
                self._mic_error = None

                try:
                    rate = int(sd.query_devices(kind="input")["default_samplerate"])
                    self._clap_detector.rate = rate
                    self._mic = sd.InputStream(
                        channels=1,
                        dtype="float32",
                        samplerate=rate,
                        blocksize=max(1, rate // _vg.AUDIO_BLOCKS_PER_SECOND),
                        callback=self._clap_detector.listen,
                    )
                    self._mic.start()
                    self._mic_active = True
                except (sd.PortAudioError, ValueError, OSError) as exc:
                    self._mic_active = False
                    self._mic_error = str(exc)

    def stop(self) -> None:
        with self._lock:
            if self._eye_detector is not None:
                try:
                    self._eye_detector.close()
                finally:
                    self._eye_detector = None
            self._blink_counter = None
            self._mood_system = None
            self._last_face = None
            self._last_pred = None

            mic = self._mic
            self._mic = None
            self._mic_active = False
            self._clap_detector = None
            self._last_output = None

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
        if live.shape[1] != 640:
            scale = 640.0 / live.shape[1]
            live = cv2.resize(live, (640, int(live.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)

        with self._lock:
            if (
                self._clap_detector is None
                or not self._variants
                or self._mood_system is None
                or self._eye_detector is None
                or self._blink_counter is None
            ):
                return live

            # 1. Proses Audio Tepukan Tangan
            while True:
                try:
                    self._clap_detector.events.get_nowait()
                except Empty:
                    break
                self._total_claps += 1
                self._selected_color = (self._selected_color + 1) % len(self._variants)
                self._last_clap = monotonic()

            # 2. Tahap A: Expression Mood + Emoticon (ambil emotikon tanpa header/footer STM Mood Detector)
            clean_bg = live.copy()
            mood_view, face, _, pred = self._mood_system.process_frame(
                live.copy(),
                use_temporal=True,
                show_pipeline=False,
                emoticon_mode=_EMO_MODES[self._emo_idx],
                fps=fps,
            )
            self._last_face = face
            self._last_pred = pred

            out = clean_bg
            h = out.shape[0]
            if mood_view.shape[:2] == out.shape[:2]:
                out[42 : h - 26, :] = mood_view[42 : h - 26, :]

            # 3. Tahap B: Deteksi Landmark Mata -> Penempatan Kacamata Otomatis + Hitung Kedipan
            timestamp_ms = int((time.perf_counter() - self._start_time) * 1000)
            if timestamp_ms <= self._last_ts_ms:
                timestamp_ms = self._last_ts_ms + 1
            self._last_ts_ms = timestamp_ms

            eyes = self._eye_detector.detect_eyes(clean_bg, timestamp_ms)
            if eyes is not None:
                left_eye, right_eye = eyes
                self._blink_counter.update(left_eye, right_eye)
                _overlay_glasses_from_eyes(out, self._variants[self._selected_color], left_eye, right_eye)
                if self._show_landmarks:
                    self._eye_detector.draw_eyes(out, left_eye, right_eye)
                self._face_detected = True
            else:
                self._face_detected = False

            self._blink_counter.draw_hud(out)
            _draw_fps(out, fps)

            self._last_fps = fps
            self._last_output = out.copy()
            return out

    def handle_action(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._blink_counter is None or self._mood_system is None:
                return {"ok": False, "message": "Runner WinkBeat belum aktif."}

            if action == "cycle_color":
                if self._variants:
                    self._selected_color = (self._selected_color + 1) % len(self._variants)
                colors = getattr(_vg, "COLORS", [("Original", None)])
                cname = colors[self._selected_color % len(colors)][0]
                return {"ok": True, "color_name": cname}

            if action == "set_clap_threshold":
                val = float(np.clip(float(payload.get("value", _vg.DEFAULT_THRESHOLD)), 0.005, 0.200))
                self._clap_threshold = val
                if self._clap_detector is not None:
                    self._clap_detector.threshold = val
                return {"ok": True, "threshold": round(val, 4)}

            if action == "reset_blink":
                self._blink_counter.reset()
                return {"ok": True, "message": "Hitungan kedipan di-reset ke 0."}

            if action == "toggle_landmarks":
                self._show_landmarks = not self._show_landmarks
                return {"ok": True, "show_landmarks": self._show_landmarks}

            if action == "set_ear_threshold":
                val = float(payload.get("value", 0.21))
                self._blink_counter.ear_threshold = float(np.clip(val, 0.10, 0.35))
                return {"ok": True, "ear_threshold": self._blink_counter.ear_threshold}

            if action == "calibrate_mood":
                self._mood_system.classifier.start_calibration()
                return {"ok": True, "message": "Kalibrasi wajah NETRAL dimulai (20 frame)."}

            if action == "cycle_emoticon":
                self._emo_idx = (self._emo_idx + 1) % len(_EMO_MODES)
                return {"ok": True, "emoticon_mode": _EMO_MODES[self._emo_idx]}

            if action == "screenshot":
                if self._last_output is None:
                    return {"ok": False, "message": "Belum ada frame untuk disimpan."}
                OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                fname = f"winkbeat_{int(time.time())}.png"
                out_path = OUTPUTS_DIR / fname
                cv2.imwrite(str(out_path), self._last_output)
                return {
                    "ok": True,
                    "filename": fname,
                    "url": f"/api/mood/screenshots/{fname}",
                    "message": f"Screenshot WinkBeat disimpan: {fname}",
                }

        return {"ok": False, "message": f"Aksi tidak dikenal: {action}"}

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._blink_counter is None or self._mood_system is None:
                return {"feature": self.feature_id, "active": False}

            colors = getattr(_vg, "COLORS", [("Original", None)])
            cname = colors[self._selected_color % len(colors)][0]
            pred = self._last_pred
            return {
                "feature": self.feature_id,
                "active": True,
                "fps": round(self._last_fps, 1),
                "tracking_status": "aktif" if self._face_detected else "mencari wajah",
                "next_guide": "Otomatis terpasang pada landmark mata (tepuk tangan untuk ganti warna)",
                "clicks_count": 3,
                "color_name": cname,
                "mic_active": self._mic_active,
                "total_claps": self._total_claps,
                "sound_level": round(float(self._clap_detector.meter), 4) if self._clap_detector else 0.0,
                "trigger": round(float(self._clap_detector.trigger), 4) if self._clap_detector else 0.0,
                "blink_count": self._blink_counter.blink_count,
                "ear": round(self._blink_counter.last_ear, 4),
                "is_blinking": self._blink_counter.is_blinking,
                "mood_label": MOOD_LABELS_ID.get(pred.mood, "NETRAL") if pred is not None else "-",
                "emoticon_mode": _EMO_MODES[self._emo_idx],
                "calibrating": self._mood_system.classifier.is_calibrating,
                "calibrated": self._mood_system.classifier.is_calibrated,
            }