"""
Modul Klasifikasi Mood Berbasis Aturan Fuzzy / Geometri (Tanpa Deep Learning).

Mengklasifikasikan 4 mood utama yang fokus & stabil:
- happy   (Senang)
- sad     (Sedih)
- angry   (Marah)
- neutral (Netral)

Fitur utama:
1. Kalibrasi wajah Netral pengguna secara real-time (otomatis saat buka webcam atau tombol [C])
   agar perbedaan proporsi wajah, ketebalan bibir, dan bentuk alis tiap individu ternormalisasi.
2. Sistem skoring berbasis aturan fuzzy dengan deadzone netral & syarat koroborasi multi-fitur
   (menghilangkan pemicu palsu saat wajah diam/netral dan tidak memberi skor gratis ke sedih).
3. Stabilitas Temporal Berlapis (Feature Median + Feature EMA + Score EMA + Hysteresis + Jeda 1.5 Detik):
   - Rolling Median 5 frame pada fitur wajah -> membuang lonjakan 1-2 frame akibat kedipan/noise kamera
   - Time-Normalized EMA pada fitur & skor (konsisten di 15 FPS hingga 60 FPS)
   - Hysteresis margin (0.10) mencegah osilasi saat dua skor berdekatan
   - Jeda transisi & minimum hold (default 1.5 detik) agar emoticon tidak berkedip/acak
   - Toleransi gangguan sesaat (blink/jitter grace 0.30 detik) agar progres konfirmasi stabil
"""

from __future__ import annotations

from collections import deque
import math
import time
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence

import numpy as np

from .feature_extractor import FacialFeatures

MOODS = ("happy", "sad", "angry", "neutral")

_FEATURE_FIELDS = (
    "smile_curvature",
    "mouth_width_ratio",
    "mouth_openness",
    "mouth_height_ratio",
    "teeth_ratio",
    "brow_eye_gap",
    "brow_inner_drop",
    "eye_openness",
    "glabella_furrow",
)


@dataclass
class MoodPrediction:
    """Hasil prediksi mood lengkap dengan distribusi skor & status jeda transisi."""

    mood: str
    confidence: float
    scores: Dict[str, float]
    calibrated: bool
    raw_mood: str = ""
    pending_mood: Optional[str] = None
    transition_progress: float = 0.0


def _ramp(x: float, lo: float, hi: float) -> float:
    """Fungsi keanggotaan fuzzy linier (naik dari 0 pada lo ke 1 pada hi)."""
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _median_features(samples: Sequence[FacialFeatures]) -> FacialFeatures:
    """Menghitung median per-fitur untuk membuang outlier/jitter 1-2 frame."""
    if len(samples) == 1:
        return samples[0]
    vals = {
        name: float(np.median([getattr(s, name) for s in samples]))
        for name in _FEATURE_FIELDS
    }
    return FacialFeatures(**vals)


def _blend_features(prev: FacialFeatures, curr: FacialFeatures, alpha: float) -> FacialFeatures:
    """Exponential Moving Average per-fitur agar pembacaan ekspresi halus."""
    inv = 1.0 - alpha
    vals = {
        name: float(alpha * getattr(curr, name) + inv * getattr(prev, name))
        for name in _FEATURE_FIELDS
    }
    return FacialFeatures(**vals)


class RuleBasedMoodClassifier:
    """Klasifier 4 mood berbasis aturan geometris & fuzzy dengan stabilisasi temporal berlapis."""

    # Baseline antropometris bawaan apabila pengguna belum melakukan kalibrasi [C]
    DEFAULT_BASELINE = FacialFeatures(
        smile_curvature=0.0,
        mouth_width_ratio=0.34,
        mouth_openness=0.26,
        mouth_height_ratio=0.09,
        teeth_ratio=0.02,
        brow_eye_gap=0.19,
        brow_inner_drop=0.0,
        eye_openness=0.52,
        glabella_furrow=0.85,
    )

    def __init__(
        self,
        smoothing_alpha: float = 0.20,
        calibration_frames: int = 20,
        mood_change_delay: float = 1.5,
        hysteresis_margin: float = 0.10,
        ema_tau: float = 0.28,
        blink_grace_sec: float = 0.30,
        feat_window: int = 5,
        feat_tau: float = 0.15,
    ):
        self.smoothing_alpha = smoothing_alpha
        self.calibration_frames = calibration_frames
        self.mood_change_delay = max(0.0, float(mood_change_delay))
        self.hysteresis_margin = max(0.0, float(hysteresis_margin))
        self.ema_tau = max(0.05, float(ema_tau))
        self.blink_grace_sec = max(0.0, float(blink_grace_sec))
        self.feat_window = max(1, int(feat_window))
        self.feat_tau = max(0.04, float(feat_tau))

        self.baseline: FacialFeatures = self.DEFAULT_BASELINE
        self.is_calibrated: bool = False
        self._calib_buffer: List[FacialFeatures] = []
        self._calibrating: bool = False

        # State temporal untuk filter fitur + EMA skor + jeda perubahan emoticon
        self._feat_history: Deque[FacialFeatures] = deque(maxlen=self.feat_window)
        self._ema_features: Optional[FacialFeatures] = None
        self._ema_scores: Optional[Dict[str, float]] = None
        self._last_timestamp: Optional[float] = None
        self._displayed_mood: Optional[str] = None
        self._last_change_time: float = 0.0
        self._pending_mood: Optional[str] = None
        self._pending_elapsed: float = 0.0
        self._pending_miss_time: float = 0.0

    def start_calibration(self) -> None:
        """Memulai perekaman baseline wajah Netral selama N frame."""
        self._calib_buffer.clear()
        self._calibrating = True

    @property
    def is_calibrating(self) -> bool:
        return self._calibrating

    @property
    def calibration_progress(self) -> float:
        if not self._calibrating:
            return 1.0 if self.is_calibrated else 0.0
        return min(1.0, len(self._calib_buffer) / float(self.calibration_frames))

    def reset_calibration(self) -> None:
        self.baseline = self.DEFAULT_BASELINE
        self.is_calibrated = False
        self._calib_buffer.clear()
        self._calibrating = False
        self.reset_temporal()

    def reset_temporal(self) -> None:
        self._feat_history.clear()
        self._ema_features = None
        self._ema_scores = None
        self._last_timestamp = None
        self._displayed_mood = None
        self._last_change_time = 0.0
        self._pending_mood = None
        self._pending_elapsed = 0.0
        self._pending_miss_time = 0.0

    def _update_calibration(self, feat: FacialFeatures) -> None:
        self._calib_buffer.append(feat)
        if len(self._calib_buffer) >= self.calibration_frames:
            self.baseline = _median_features(self._calib_buffer)
            self.is_calibrated = True
            self._calibrating = False
            self.reset_temporal()

    def _compute_raw_scores(self, f: FacialFeatures) -> Dict[str, float]:
        b = self.baseline

        # Hitung deviasi relatif terhadap baseline Netral
        d_curve = f.smile_curvature - b.smile_curvature
        d_width = f.mouth_width_ratio - b.mouth_width_ratio
        d_teeth = f.teeth_ratio - b.teeth_ratio
        d_gap = f.brow_eye_gap - b.brow_eye_gap
        d_drop = f.brow_inner_drop - b.brow_inner_drop
        d_furrow = f.glabella_furrow - b.glabella_furrow

        # 1. HAPPY (Senang):
        #    - Sudut bibir melengkung ke atas (d_curve > 0.055)
        #    - Mulut melebar (d_width > 0.025) & opsional gigi terlihat (d_teeth > 0.045)
        #    - Tidak lagi dihukum saat tertawa/tersenyum lebar dengan mulut terbuka
        #    - Tetap diredam bila alis menukik tajam marah (menghindari seringai marah dianggap senang)
        not_angry_brows = 1.0 - _ramp(d_drop, 0.022, 0.055)
        happy_curve = _ramp(d_curve, 0.055, 0.22)
        happy_width = _ramp(d_width, 0.025, 0.14)
        happy_teeth = _ramp(d_teeth, 0.045, 0.20)
        happy_core = 0.60 * happy_curve + 0.24 * happy_width + 0.16 * happy_teeth
        if happy_curve <= 0.05 and not (happy_width > 0.35 and happy_teeth > 0.35):
            # Mencegah fluktuasi lebar bibir semata memicu Senang tanpa kelengkungan senyum
            happy_core *= 0.55
        happy_score = happy_core * (0.35 + 0.65 * not_angry_brows)
        if happy_curve > 0.30 and (happy_width > 0.20 or happy_teeth > 0.20):
            happy_score += 0.22 * happy_curve
        elif happy_curve > 0.65:
            happy_score += 0.12 * happy_curve

        # 2. ANGRY (Marah):
        #    - Alis menukik ke tengah (d_drop > 0.015 -> minimal ~3px, menolak noise 1-2px)
        #    - Alis turun mendekati mata (-d_gap > 0.014)
        #    - Kerutan vertikal glabella meningkat (d_furrow > 0.35)
        #    - Tidak sedang tersenyum; wajib ada sinyal alis agar cemberut biasa tidak salah jadi marah
        not_smiling = 1.0 - _ramp(d_curve, 0.05, 0.16)
        angry_tilt = _ramp(d_drop, 0.015, 0.050)
        angry_low_brow = _ramp(-d_gap, 0.014, 0.050)
        angry_furrow = _ramp(d_furrow, 0.35, 1.35)
        angry_mouth = _ramp(-d_curve, 0.035, 0.18)
        angry_score = (
            0.42 * angry_tilt
            + 0.24 * angry_low_brow
            + 0.20 * angry_furrow
            + 0.14 * angry_mouth
        ) * (0.20 + 0.80 * not_smiling)
        if max(angry_tilt, angry_low_brow) < 0.15:
            # Tanpa penurunan/kemiringan alis, kerutan cahaya atau cemberut saja bukan Marah
            angry_score *= 0.45
        if angry_tilt > 0.30 and (angry_low_brow > 0.22 or angry_furrow > 0.28):
            angry_score += 0.24
        elif angry_low_brow > 0.35 and angry_furrow > 0.35:
            angry_score += 0.18

        # 3. SAD (Sedih):
        #    - Sudut bibir melengkung ke bawah / cemberut (-d_curve > 0.060)
        #    - Bagian dalam alis terangkat / miring sedih (-d_drop > 0.015)
        #    - Tidak ada skor gratis dari mulut tertutup -> 0.0 saat wajah Netral!
        sad_frown = _ramp(-d_curve, 0.060, 0.24)
        sad_brow = _ramp(-d_drop, 0.015, 0.050)
        sad_not_angry = 1.0 - _ramp(d_drop, 0.014, 0.042)
        sad_not_furrowed = 1.0 - _ramp(d_furrow, 0.55, 1.40)
        sad_not_laughing = 1.0 - _ramp(d_teeth, 0.08, 0.22)
        sad_score = (
            (0.62 * sad_frown + 0.38 * sad_brow)
            * (0.25 + 0.75 * sad_not_angry)
            * (0.55 + 0.45 * sad_not_furrowed)
            * (0.40 + 0.60 * sad_not_laughing)
        )
        if sad_frown > 0.30 and sad_brow > 0.22:
            sad_score += 0.24
        elif sad_frown > 0.60 and sad_not_angry > 0.70:
            sad_score += 0.14 * sad_frown

        # 4. NEUTRAL (Netral):
        #    - Jangkar kuat & tenang ketika tidak ada ekspresi yang benar-benar jelas (max_expr > ~0.35)
        max_expr = max(happy_score, angry_score, sad_score)
        neutral_score = float(np.clip(0.68 - 0.92 * max_expr, 0.06, 0.88))

        raw = {
            "happy": float(max(0.0, happy_score)),
            "sad": float(max(0.0, sad_score)),
            "angry": float(max(0.0, angry_score)),
            "neutral": float(max(0.0, neutral_score)),
        }

        total = sum(raw.values()) + 1e-6
        return {k: v / total for k, v in raw.items()}

    def predict(
        self,
        features: FacialFeatures,
        use_temporal_smoothing: bool = True,
        timestamp: Optional[float] = None,
    ) -> MoodPrediction:
        if self._calibrating:
            self._update_calibration(features)
            neutral_scores = {m: (0.91 if m == "neutral" else 0.03) for m in MOODS}
            return MoodPrediction(
                mood="neutral",
                confidence=0.91,
                scores=neutral_scores,
                calibrated=self.is_calibrated,
                raw_mood="neutral",
            )

        if not use_temporal_smoothing:
            probs = self._compute_raw_scores(features)
            best_mood = max(probs.items(), key=lambda kv: kv[1])[0]
            return MoodPrediction(
                mood=best_mood,
                confidence=float(probs[best_mood]),
                scores=dict(probs),
                calibrated=self.is_calibrated,
                raw_mood=best_mood,
            )

        now = time.monotonic() if timestamp is None else float(timestamp)
        if self._last_timestamp is None:
            dt = 0.0
        else:
            dt = float(np.clip(now - self._last_timestamp, 0.0, 0.5))
        self._last_timestamp = now

        # 1. Stabilisasi Fitur (Rolling Median + Time-Normalized Feature EMA) sebelum klasifikasi
        self._feat_history.append(features)
        med_feat = _median_features(self._feat_history)
        if self._ema_features is None:
            self._ema_features = med_feat
        else:
            alpha_f = (1.0 - math.exp(-dt / self.feat_tau)) if dt > 0.0 else 0.35
            alpha_f = float(np.clip(alpha_f, 0.06, 0.70))
            self._ema_features = _blend_features(self._ema_features, med_feat, alpha_f)

        probs = self._compute_raw_scores(self._ema_features)

        # 2. Time-Normalized Exponential Moving Average pada skor (konsisten di berbagai FPS)
        if self._ema_scores is None:
            self._ema_scores = dict(probs)
        else:
            alpha = (1.0 - math.exp(-dt / self.ema_tau)) if dt > 0.0 else self.smoothing_alpha
            alpha = float(np.clip(alpha, 0.04, 0.60))
            self._ema_scores = {
                m: alpha * probs[m] + (1.0 - alpha) * self._ema_scores[m]
                for m in MOODS
            }

        final_scores = self._ema_scores
        top_mood = max(final_scores.items(), key=lambda kv: kv[1])[0]

        # 3. Inisialisasi mood pertama kali langsung tampil (tanpa menunggu kosong di awal)
        if self._displayed_mood is None:
            self._displayed_mood = top_mood
            self._last_change_time = now
            self._pending_mood = None
            self._pending_elapsed = 0.0
            self._pending_miss_time = 0.0
            return MoodPrediction(
                mood=self._displayed_mood,
                confidence=float(final_scores[self._displayed_mood]),
                scores=dict(final_scores),
                calibrated=self.is_calibrated,
                raw_mood=top_mood,
            )

        # 4. Hysteresis: mood baru harus unggul minimal sebesar hysteresis_margin dari mood aktif
        curr_score = final_scores[self._displayed_mood]
        top_score = final_scores[top_mood]
        if top_mood != self._displayed_mood and (top_score >= curr_score + self.hysteresis_margin):
            candidate = top_mood
        else:
            candidate = self._displayed_mood

        # 5. Jeda Transisi (Dwell Confirmation + Minimum Cooldown Hold 1-2 detik)
        if self.mood_change_delay <= 0.0:
            self._displayed_mood = candidate
            self._pending_mood = None
            self._pending_elapsed = 0.0
            self._pending_miss_time = 0.0
        elif candidate == self._displayed_mood:
            if self._pending_mood is not None:
                self._pending_miss_time += dt
                if self._pending_miss_time > self.blink_grace_sec:
                    self._pending_mood = None
                    self._pending_elapsed = 0.0
                    self._pending_miss_time = 0.0
        else:
            if candidate == self._pending_mood:
                self._pending_elapsed += dt
                self._pending_miss_time = 0.0
            else:
                self._pending_mood = candidate
                self._pending_elapsed = dt
                self._pending_miss_time = 0.0

            since_last_change = now - self._last_change_time
            if (
                self._pending_elapsed >= self.mood_change_delay
                and since_last_change >= self.mood_change_delay
            ):
                self._displayed_mood = self._pending_mood
                self._last_change_time = now
                self._pending_mood = None
                self._pending_elapsed = 0.0
                self._pending_miss_time = 0.0

        transition_progress = 0.0
        if self._pending_mood is not None and self.mood_change_delay > 0.0:
            since_last_change = max(0.0, now - self._last_change_time)
            effective_wait = min(self._pending_elapsed, since_last_change)
            transition_progress = float(np.clip(effective_wait / self.mood_change_delay, 0.0, 1.0))

        return MoodPrediction(
            mood=self._displayed_mood,
            confidence=float(final_scores[self._displayed_mood]),
            scores=dict(final_scores),
            calibrated=self.is_calibrated,
            raw_mood=top_mood,
            pending_mood=self._pending_mood,
            transition_progress=transition_progress,
        )
