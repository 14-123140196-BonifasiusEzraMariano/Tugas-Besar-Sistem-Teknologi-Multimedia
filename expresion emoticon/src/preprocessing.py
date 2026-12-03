"""
Modul Pra-pemrosesan Citra Digital (Preprocessing) — Dioptimasi Real-Time (30+ FPS).

Teknik Sistem Teknologi Multimedia yang diterapkan:
- Gray World White Balance berbasis 3-channel LUT (Look-Up Table) uint8
- Downsampling piramida spasial (0.5x) untuk segmentasi kulit & deteksi wajah cepat
- Konversi Ruang Warna (BGR -> YCrCb, HSV, Grayscale)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessedFrame:
    """Kumpulan representasi ruang warna dari satu frame citra."""

    bgr: np.ndarray
    wb_lut: np.ndarray
    detect_scale: float
    small_bgr: np.ndarray
    small_gray: np.ndarray
    small_ycrcb: np.ndarray
    small_hsv: np.ndarray


_LUT_IDX = np.arange(256, dtype=np.float32)


def compute_gray_world_lut(bgr_sample: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """
    Menghitung Look-Up Table (1, 256, 3) untuk Gray World White Balance yang aman untuk wajah dekat.

    Saat wajah berada dekat kamera, piksel kulit mendominasi >30-80% area frame sehingga
    Gray World naive akan meredam kanal merah (R) dan menaikkan biru (B) yang merusak
    segmentasi kulit & warna bibir. Solusi klasik: estimasi iluminasi diprioritaskan dari
    piksel non-kulit (latar) dan pengurangan kanal R diredam halus saat kulit mendominasi frame.
    """
    b = bgr_sample[:, :, 0].astype(np.int16)
    g = bgr_sample[:, :, 1].astype(np.int16)
    r = bgr_sample[:, :, 2].astype(np.int16)

    # Deteksi cepat piksel kulit hangat jenuh (bukan tembok krem/beige pucat di mana R-B <= 32)
    # agar Gray World tetap menetralkan tembok krem, namun tidak membirukan wajah close-up.
    warm_skin_like = (r - b >= 42) & (r - g >= 10) & (r > 85)
    total_px = max(1, bgr_sample.shape[0] * bgr_sample.shape[1])
    skin_frac = float(np.count_nonzero(warm_skin_like)) / float(total_px)

    mean_b, mean_g, mean_r, _ = cv2.mean(bgr_sample)

    # Jika area hangat/kulit besar (>25%), gunakan piksel latar non-kulit bila masih cukup (>=22%)
    if skin_frac > 0.25 and (1.0 - skin_frac) >= 0.22:
        bg_mask = (~warm_skin_like).astype(np.uint8) * 255
        bg_b, bg_g, bg_r, _ = cv2.mean(bgr_sample, mask=bg_mask)
        # Blending halus berdasarkan dominasi kulit agar tidak ada lonjakan warna antar-frame
        bg_weight = float(np.clip((skin_frac - 0.25) / 0.30, 0.0, 0.85))
        mean_b = (1.0 - bg_weight) * mean_b + bg_weight * bg_b
        mean_g = (1.0 - bg_weight) * mean_g + bg_weight * bg_g
        mean_r = (1.0 - bg_weight) * mean_r + bg_weight * bg_r

    mean_b += 1e-6
    mean_g += 1e-6
    mean_r += 1e-6
    gray_avg = (mean_b + mean_g + mean_r) / 3.0

    gain_b = float(np.clip(gray_avg / mean_b, 0.75, 1.35))
    gain_g = float(np.clip(gray_avg / mean_g, 0.75, 1.35))
    gain_r = float(np.clip(gray_avg / mean_r, 0.75, 1.35))

    # Jika kulit mengisi hampir seluruh frame (>45%) dan WB hendak mendinginkan citra (gain_r < 1),
    # redam kekuatan WB agar rona kulit alami & kemerahan bibir tidak berubah kebiruan/pucat.
    eff_strength = strength
    if skin_frac > 0.45 and gain_r < 1.0:
        damp = float(np.clip(1.0 - (skin_frac - 0.45) / 0.45, 0.22, 1.0))
        eff_strength = strength * damp

    s_b = 1.0 + eff_strength * (gain_b - 1.0)
    s_g = 1.0 + eff_strength * (gain_g - 1.0)
    s_r = 1.0 + eff_strength * (gain_r - 1.0)

    lut = np.empty((1, 256, 3), dtype=np.uint8)
    lut[0, :, 0] = np.clip(_LUT_IDX * s_b, 0, 255).astype(np.uint8)
    lut[0, :, 1] = np.clip(_LUT_IDX * s_g, 0, 255).astype(np.uint8)
    lut[0, :, 2] = np.clip(_LUT_IDX * s_r, 0, 255).astype(np.uint8)
    return lut


def apply_gray_world_wb(bgr: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """Kompensasi keseimbangan putih (White Balance) metode Gray World memakai LUT."""
    lut = compute_gray_world_lut(bgr, strength=strength)
    return cv2.LUT(bgr, lut)


class ImagePreprocessor:
    """Pipeline pra-pemrosesan citra berbasis pengolahan citra klasik berkecepatan tinggi."""

    def __init__(self, wb_strength: float = 0.45, detect_width: int = 320):
        self.wb_strength = wb_strength
        self.detect_width = detect_width

    def process(self, bgr: np.ndarray) -> PreprocessedFrame:
        h, w = bgr.shape[:2]

        # 1. Downsampling spasial ke skala deteksi (320x240) -> 4x lebih sedikit piksel + anti-noise alami
        if w > self.detect_width:
            scale = self.detect_width / float(w)
            small_bgr = cv2.resize(bgr, (self.detect_width, max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            small_bgr = cv2.GaussianBlur(bgr, (3, 3), 0)

        # 2. Hitung LUT Gray World dari citra kecil; terapkan di resolusi kecil saja (ROI wajah akan memakai LUT sama)
        lut = compute_gray_world_lut(small_bgr, strength=self.wb_strength)
        small_balanced = cv2.LUT(small_bgr, lut)

        # 3. Konversi ruang warna YCrCb & HSV pada skala deteksi
        small_ycrcb = cv2.cvtColor(small_balanced, cv2.COLOR_BGR2YCrCb)
        small_hsv = cv2.cvtColor(small_balanced, cv2.COLOR_BGR2HSV)
        small_gray = small_ycrcb[:, :, 0]

        return PreprocessedFrame(
            bgr=bgr,
            wb_lut=lut,
            detect_scale=scale,
            small_bgr=small_balanced,
            small_gray=small_gray,
            small_ycrcb=small_ycrcb,
            small_hsv=small_hsv,
        )
