"""
Modul Deteksi Wajah Klasik (Tanpa Deep Learning) — Optimal Jarak Dekat & Agak Dekat, Anti-Tangan & Tahan Pencahayaan.

Teknik Sistem Teknologi Multimedia yang diterapkan:
1. Segmentasi Warna Kulit Multi-Ruang Warna (YCrCb + HSV + Dominasi Merah RGB) dengan:
   - Adaptasi krominansi kulit dari wajah terverifikasi + fallback otomatis saat pencahayaan/jarak berubah mendadak
   - Pemulihan kilau layar/glare spekular pada dahi/pipi saat wajah sangat dekat dengan kamera (Pass-2 relaksasi)
2. Operasi Morfologi Citra (Opening, Closing, Hole Filling) + Filter Solidity Lokal cepat berbasis kontur
   (menolak jari/tangan, tetap meloloskan wajah dekat yang menyatu dengan leher/bahu setelah pemisahan leher).
3. Pemisahan Kepala dari Leher/Bahu (Proyeksi Integral Horizontal terhalus) dan
   Pemisahan Blob Besar/Menyatu (Distance Transform ber-padding + Pencarian Struktural Pasangan Mata Klasik).
4. Verifikasi Struktural Wajah (Non-DL) Adaptif Jarak Dekat:
   - Referensi kecerahan kulit lokal per-sisi (kiri & kanan terpisah -> tahan pencahayaan samping & silau)
   - Pencarian pita vertikal mata & mulut fleksibel (tahan poni tebal, dahi terpotong tepi atas, dagu dekat tepi bawah)
   - Verifikasi pasangan mata interior-kulit simetris + pemisah pangkal hidung (menolak rak/garis horizontal & kepalan tangan)
   - Verifikasi bibir/mulut multi-cue (RGB bibir + Pseudo-Hue (R-G)/(R+G) + kontras Cr + tepi/rongga)
   - Penyelarasan batas dahi berbasis posisi mata & rambut gelap (mencegah alis terpotong pada wajah berponi)
5. Nilai Kepercayaan Berbasis Jarak Kamera (Distance Confidence):
   - Zona optimal agak dekat: 45%-72% tinggi frame (puncak 99% di 58% ≈ jarak 35-55 cm).
6. Smoothing Temporal Adaptif Kecepatan (Velocity-Adaptive EMA + Deadzone mikro-jitter) + IoU Tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .preprocessing import PreprocessedFrame


@dataclass
class FaceBox:
    """Koordinat kotak deteksi wajah, skor struktural, dan kepercayaan berbasis jarak kamera."""

    x: int
    y: int
    w: int
    h: int
    score: float
    distance_confidence: float = 0.0
    distance_status: str = "Optimal"

    @property
    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


def compute_distance_confidence(face_h: int, frame_h: int) -> Tuple[float, str]:
    """
    Menghitung nilai kepercayaan (0.0 - 1.0) berdasarkan kedekatan wajah ke kamera.

    Rasio h_ratio = face_h / frame_h:
      - Zona optimal (agak dekat, resolusi mata & bibir tajam, tidak dekat sekali):
            0.45 .. 0.72 (puncak 0.99 di h_ratio = 0.58 ≈ jarak ~35-55 cm dari webcam)
      - Sedang / agak jauh (0.32 .. 0.45): 0.78 .. 0.93 ("Agak Jauh")
      - Terlalu jauh (< 0.32): turun dari 0.78 ke 0.25 ("Terlalu Jauh")
      - Terlalu dekat (> 0.72): turun perlahan dari 0.93 ke 0.60 ("Agak Dekat" / "Terlalu Dekat")
    """
    if frame_h <= 0 or face_h <= 0:
        return 0.0, "Jauh"

    h_ratio = face_h / float(frame_h)

    if 0.45 <= h_ratio <= 0.72:
        dist_from_peak = abs(h_ratio - 0.58) / 0.14
        conf = 0.99 - 0.06 * (dist_from_peak ** 2)
        return float(np.clip(conf, 0.93, 0.99)), "Optimal"

    if h_ratio < 0.45:
        if h_ratio >= 0.32:
            t = (h_ratio - 0.32) / (0.45 - 0.32)
            conf = 0.78 + 0.15 * t
            return float(np.clip(conf, 0.78, 0.93)), "Agak Jauh"
        t = float(np.clip((h_ratio - 0.12) / (0.32 - 0.12), 0.0, 1.0))
        conf = 0.25 + 0.53 * (t ** 0.85)
        return float(np.clip(conf, 0.20, 0.78)), "Terlalu Jauh"

    t = float(np.clip((h_ratio - 0.72) / (0.98 - 0.72), 0.0, 1.0))
    conf = 0.93 - 0.33 * t
    status = "Terlalu Dekat" if h_ratio > 0.83 else "Agak Dekat"
    return float(np.clip(conf, 0.58, 0.93)), status


def _build_ellipse_mask(w: int, h: int, rx_frac: float = 0.43, ry_frac: float = 0.45) -> np.ndarray:
    """Membuat mask elips interior wajah (mengabaikan sudut luar persegi yang berisi background)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * rx_frac), int(h * ry_frac)), 0, 0, 360, 255, -1)
    return mask > 0


def _smooth_1d(arr: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Smoothing 1D cepat dengan edge-padding (tanpa artefak penurunan di tepi array)."""
    if arr.size < ksize:
        return arr
    pad = ksize // 2
    padded = np.pad(arr, (pad, ksize - 1 - pad), mode="edge")
    kernel = np.ones(ksize, dtype=np.float32) / float(ksize)
    return np.convolve(padded, kernel, mode="valid")


class ClassicalFaceDetector:
    """Detektor wajah murni pengolahan citra digital (dioptimasi akurasi jarak dekat & real-time)."""

    # Rentang warna kulit standar (Y maksimal 255 agar dahi/pipi terang close-up tidak berlubang)
    _YCRCB_LO = np.array([20, 127, 70], dtype=np.uint8)
    _YCRCB_HI = np.array([255, 184, 136], dtype=np.uint8)
    _HSV_LO1 = np.array([0, 16, 28], dtype=np.uint8)
    _HSV_HI1 = np.array([28, 240, 255], dtype=np.uint8)
    _HSV_LO2 = np.array([160, 16, 28], dtype=np.uint8)
    _HSV_HI2 = np.array([179, 240, 255], dtype=np.uint8)

    # Rentang relaksasi (Pass-2 fallback khusus close-up silau layar / cahaya dingin / redup)
    _YCRCB_LO_REL = np.array([14, 122, 66], dtype=np.uint8)
    _YCRCB_HI_REL = np.array([255, 190, 144], dtype=np.uint8)
    _HSV_LO1_REL = np.array([0, 10, 20], dtype=np.uint8)
    _HSV_HI1_REL = np.array([32, 248, 255], dtype=np.uint8)
    _HSV_LO2_REL = np.array([154, 10, 20], dtype=np.uint8)
    _HSV_HI2_REL = np.array([179, 248, 255], dtype=np.uint8)

    # Mask elips interior pre-alokasi untuk ROI verifikasi 48x60
    _ELLIPSE_48x60 = _build_ellipse_mask(48, 60, 0.43, 0.45)
    _ELLIPSE_48x60_WIDE = _build_ellipse_mask(48, 60, 0.45, 0.48)

    # 3 pita vertikal kandidat mata pada ROI 48x60:
    # (ey1, ey2, my1, my2, eye_rel_y, band_prior)
    # Pita utama kanonik (10..31) diprioritaskan; pita atas/bawah aktif saat poni tebal atau dahi/dagu terpotong tepi.
    _EYE_BANDS: Tuple[Tuple[int, int, int, int, float, float], ...] = (
        (10, 31, 35, 57, 0.35, 1.00),  # Kanonik normal & close-up standar
        (2, 20, 26, 48, 0.19, 0.89),   # Mata sangat tinggi (poni tebal / dahi terpotong tepi atas)
        (18, 37, 42, 60, 0.46, 0.91),  # Mata agak rendah (dagu/mulut dekat tepi bawah frame)
    )

    def __init__(
        self,
        min_face_size: int = 64,
        smoothing_alpha: float = 0.28,
        max_missed_frames: int = 8,
    ):
        self.min_face_size = min_face_size
        self.smoothing_alpha = smoothing_alpha
        self.max_missed_frames = max_missed_frames

        self._prev_box: Optional[np.ndarray] = None
        self._missed_count: int = 0
        # Model krominansi kulit adaptif (mean_cr, std_cr, mean_cb, std_cb) dari wajah terverifikasi
        self._skin_stats: Optional[Tuple[float, float, float, float]] = None

        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel_close_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._kernel_glare_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        self._kernel_nms = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 13))

    def reset_tracker(self) -> None:
        self._prev_box = None
        self._missed_count = 0
        self._skin_stats = None

    def _update_skin_stats(
        self,
        frame: PreprocessedFrame,
        box_small: Tuple[int, int, int, int],
        fast_adapt: bool = False,
    ) -> None:
        """Memperbarui statistik (Cr, Cb) kulit pengguna dari inti pipi-hidung wajah terverifikasi."""
        x, y, w, h = box_small
        cx1 = max(0, x + int(w * 0.25))
        cx2 = min(frame.small_ycrcb.shape[1], x + int(w * 0.75))
        cy1 = max(0, y + int(h * 0.36))
        cy2 = min(frame.small_ycrcb.shape[0], y + int(h * 0.66))
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            return

        patch = frame.small_ycrcb[cy1:cy2, cx1:cx2]
        cr = patch[:, :, 1].astype(np.float32)
        cb = patch[:, :, 2].astype(np.float32)
        valid = (cr >= 122.0) & (cr <= 186.0) & (cb >= 68.0) & (cb <= 142.0)
        if int(np.count_nonzero(valid)) < 16:
            return

        m_cr = float(np.median(cr[valid]))
        s_cr = float(np.clip(np.std(cr[valid]), 8.0, 22.0))
        m_cb = float(np.median(cb[valid]))
        s_cb = float(np.clip(np.std(cb[valid]), 8.0, 22.0))

        if self._skin_stats is None:
            self._skin_stats = (m_cr, s_cr, m_cb, s_cb)
        else:
            p_mcr, p_scr, p_mcb, p_scb = self._skin_stats
            a = 0.45 if fast_adapt else 0.22
            self._skin_stats = (
                (1.0 - a) * p_mcr + a * m_cr,
                (1.0 - a) * p_scr + a * s_cr,
                (1.0 - a) * p_mcb + a * m_cb,
                (1.0 - a) * p_scb + a * s_cb,
            )

    def build_skin_mask(
        self,
        frame: PreprocessedFrame,
        use_adaptive: bool = False,
        relaxed: bool = False,
    ) -> np.ndarray:
        """
        Menghasilkan mask biner area kulit (skala deteksi) memakai fusi:
        YCrCb + HSV + aturan dominasi merah RGB + opsional adaptasi krominansi wajah
        + pemulihan glare spekular (pada mode relaxed untuk wajah sangat dekat/silau layar).
        """
        if relaxed:
            ycrcb_mask = cv2.inRange(frame.small_ycrcb, self._YCRCB_LO_REL, self._YCRCB_HI_REL)
            hsv_low = cv2.inRange(frame.small_hsv, self._HSV_LO1_REL, self._HSV_HI1_REL)
            hsv_high = cv2.inRange(frame.small_hsv, self._HSV_LO2_REL, self._HSV_HI2_REL)
        else:
            ycrcb_mask = cv2.inRange(frame.small_ycrcb, self._YCRCB_LO, self._YCRCB_HI)
            hsv_low = cv2.inRange(frame.small_hsv, self._HSV_LO1, self._HSV_HI1)
            hsv_high = cv2.inRange(frame.small_hsv, self._HSV_LO2, self._HSV_HI2)

        hsv_mask = cv2.bitwise_or(hsv_low, hsv_high)
        combined = cv2.bitwise_and(ycrcb_mask, hsv_mask)

        b_ch = frame.small_bgr[:, :, 0].astype(np.int16)
        g_ch = frame.small_bgr[:, :, 1].astype(np.int16)
        r_ch = frame.small_bgr[:, :, 2].astype(np.int16)
        y_ch = frame.small_ycrcb[:, :, 0]
        cr_ch = frame.small_ycrcb[:, :, 1]
        cb_ch = frame.small_ycrcb[:, :, 2]
        sat_ch = frame.small_hsv[:, :, 1]

        if relaxed:
            # Lebih toleran terhadap cahaya biru layar laptop & area kulit sangat terang/glare,
            # namun tetap menolak tembok putih/abu murni (saturasi mendekati 0 & Cr/Cb netral 128).
            rgb_ok = (r_ch >= b_ch - 14) & (r_ch >= g_ch - 14)
            chroma_dev = np.abs(cr_ch.astype(np.int16) - 128) + np.abs(cb_ch.astype(np.int16) - 128)
            not_pure_white = (sat_ch >= 14) | ((cr_ch >= 129) & (chroma_dev >= 5))
            combined = np.where(rgb_ok & not_pure_white, combined, 0).astype(np.uint8)

            # Pulihkan hotspot silau/overexposure (dahi/hidung/pipi) HANYA yang berdekatan dengan kulit valid
            # dan tetap memiliki jejak rona (bukan tembok putih netral di sela jari tangan!)
            if int(np.count_nonzero(combined)) >= 120:
                skin_near = cv2.dilate(combined, self._kernel_glare_dilate, iterations=1) > 0
                glare_px = (
                    skin_near
                    & (y_ch >= 195)
                    & (cr_ch >= 118)
                    & (cr_ch <= 148)
                    & (cb_ch >= 90)
                    & (cb_ch <= 148)
                    & ((sat_ch >= 7) | (chroma_dev >= 5))
                )
                combined = np.where(glare_px, 255, combined).astype(np.uint8)
        else:
            # Aturan dominasi kanal merah ringan (Peer/Kovac relaksasi): menolak tembok abu/krem pucat
            rgb_ok = (r_ch > b_ch) & (r_ch >= g_ch - 6)
            not_gray_wall = (sat_ch >= 24) | (cr_ch >= 134)
            combined = np.where(rgb_ok & not_gray_wall, combined, 0).astype(np.uint8)

            # Jika sudah ada model kulit wajah yang sedang dilacak, saring warna background jauh (mis. kayu/tirai)
            if use_adaptive and self._skin_stats is not None:
                m_cr, s_cr, m_cb, s_cb = self._skin_stats
                cr_f = cr_ch.astype(np.float32)
                cb_f = cb_ch.astype(np.float32)
                tol_cr = max(22.0, 3.0 * s_cr)
                tol_cb = max(22.0, 3.0 * s_cb)
                adapt_ok = (np.abs(cr_f - m_cr) <= tol_cr) & (np.abs(cb_f - m_cb) <= tol_cb)
                refined = np.where(adapt_ok, combined, 0).astype(np.uint8)
                # Gunakan hasil adaptif hanya jika tidak menghapus sebagian besar kulit (mis. saat mendekat)
                if int(np.count_nonzero(refined)) >= max(240, int(np.count_nonzero(combined) * 0.35)):
                    combined = refined

            # Pulihkan hotspot kilau layar/overexposure (dahi/hidung/pipi) yang berdekatan langsung dengan kulit
            # (tetap menolak tembok putih/abu netral karena mewajibkan chroma_dev >= 6 dan batas Cr/Cb hangat-silau)
            skin_px_cnt = int(np.count_nonzero(combined))
            if skin_px_cnt >= 350:
                chroma_dev = np.abs(cr_ch.astype(np.int16) - 128) + np.abs(cb_ch.astype(np.int16) - 128)
                over_px = (
                    (y_ch >= 205)
                    & (cr_ch >= 120)
                    & (cr_ch <= 148)
                    & (cb_ch >= 90)
                    & (cb_ch <= 144)
                    & (chroma_dev >= 6)
                )
                if int(np.count_nonzero(over_px)) >= 80:
                    skin_near = cv2.blur(combined, (21, 21)) > 0
                    combined = np.where(over_px & skin_near, 255, combined).astype(np.uint8)

        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self._kernel_open, iterations=1)
        close_kernel = self._kernel_close_large if relaxed else self._kernel_close
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        min_small = max(20, int(self.min_face_size * frame.detect_scale))
        min_fill_area = min_small * min_small * 0.38

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(cleaned)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_fill_area:
                cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)

        return filled

    @staticmethod
    def _compute_local_solidity(skin_mask: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        """Menghitung solidity lokal cepat berbasis kontur eksternal di dalam sub-kotak."""
        roi = skin_mask[y : y + h, x : x + w]
        if roi.size == 0:
            return 0.0
        cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return 0.0
        largest = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < 25.0:
            return 0.0
        hull = cv2.convexHull(largest)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 1.0:
            return 0.0
        return float(np.clip(area / hull_area, 0.0, 1.0))

    def _separate_head_from_neck(
        self, skin_mask: np.ndarray, x: int, y: int, w: int, h: int, min_size: int, img_h: int
    ) -> Tuple[int, int, int, int]:
        """
        Memotong leher/dada memakai Proyeksi Integral Horizontal terhalus (1D smoothing).
        Mendukung kondisi wajah DEKAT & AGAK DEKAT ke kamera di mana leher/bahu ikut tersambung
        hingga tepi bawah frame.
        """
        if w <= 0 or h <= 0:
            return x, y, w, h

        touches_bottom = (y + h) >= (img_h - 4)
        aspect_h_over_w = h / float(w)

        if aspect_h_over_w <= 1.32 and not (touches_bottom and h > img_h * 0.56):
            return x, y, w, h

        roi = skin_mask[y : y + h, x : x + w]
        raw_widths = np.count_nonzero(roi, axis=1).astype(np.float32)
        row_widths = _smooth_1d(raw_widths, ksize=5)

        upper_end = max(8, int(h * 0.48))
        head_max_w = float(np.max(row_widths[:upper_end])) if upper_end > 0 else float(w)
        if head_max_w < min_size:
            return x, y, w, h

        search_start = min(h - 1, int(head_max_w * 0.80))
        search_end = min(h, int(head_max_w * 1.50))

        new_h = h
        if search_end - search_start >= 6:
            min_idx = search_start + int(np.argmin(row_widths[search_start:search_end]))
            neck_w = float(row_widths[min_idx])
            if neck_w <= head_max_w * 0.76:
                new_h = max(int(head_max_w * 0.86), min_idx)
            elif neck_w <= head_max_w * 0.88 or aspect_h_over_w > 1.42:
                new_h = max(int(head_max_w * 1.05), min_idx)
        elif aspect_h_over_w > 1.45:
            new_h = int(head_max_w * 1.26)

        new_h = min(h, max(min_size, new_h))

        cropped = skin_mask[y : y + new_h, x : x + w]
        col_sums = _smooth_1d(np.count_nonzero(cropped, axis=0).astype(np.float32), ksize=3)
        active_cols = np.where(col_sums > new_h * 0.14)[0]
        if len(active_cols) >= min_size:
            new_x = x + int(active_cols[0])
            new_w = int(active_cols[-1] - active_cols[0] + 1)
            return new_x, y, new_w, new_h

        return x, y, w, new_h

    def _extract_subboxes_from_merged_blob(
        self,
        skin_mask: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        min_size: int,
    ) -> List[Tuple[int, int, int, int]]:
        """
        Memecah blob kulit yang terlalu lebar atau menyatu dengan tembok/tangan menggunakan
        Distance Transform ber-padding (agar blob yang menyentuh tepi frame tetap memiliki pusat valid).
        """
        subboxes: List[Tuple[int, int, int, int]] = []
        img_h, img_w = skin_mask.shape[:2]
        roi = skin_mask[y : y + h, x : x + w]
        if roi.size == 0:
            return subboxes

        # Padding 1 piksel nol di keempat sisi agar distanceTransform akurat pada wajah dekat tepi frame
        roi_pad = cv2.copyMakeBorder(roi, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(roi_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        dist_work = dist.copy()

        # Ambil hingga 3 puncak jarak terbesar (mis. wajah + tangan yang menempel)
        for _ in range(3):
            _, max_val, _, max_loc = cv2.minMaxLoc(dist_work)
            if max_val < min_size * 0.34:
                break
            px, py = max_loc
            # Estimasi ukuran kotak wajah proporsional dari jari-jari dalam elips (max_val)
            est_w = int(np.clip(max_val * 2.15, min_size, img_w))
            est_h = int(np.clip(est_w * 1.22, min_size, img_h))
            bx = max(0, min(img_w - est_w, x + px - est_w // 2))
            by = max(0, min(img_h - est_h, y + py - int(est_h * 0.48)))
            subboxes.append((bx, by, min(est_w, img_w - bx), min(est_h, img_h - by)))

            # Suppress area sekitar puncak agar iterasi berikut menemukan objek lain
            cv2.circle(dist_work, (px, py), max(8, int(max_val * 1.15)), 0, -1)

        return subboxes

    def _find_closeup_structural_candidates(
        self,
        small_gray: np.ndarray,
        skin_mask: np.ndarray,
        min_size: int,
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """
        Pencari kandidat wajah jarak dekat berbasis struktur klasik (100% Non-DL):
        Mendeteksi pasangan puncak respons mata DI DALAM area kulit (kontras gelap lokal * Sobel-Y)
        dengan Non-Maximum Suppression, lalu memproyeksikan kotak wajah secara antropometris.
        """
        s_h, s_w = small_gray.shape[:2]
        gray_f = small_gray.astype(np.float32)

        # Kontras gelap relatif terhadap latar kulit lokal (tahan pencahayaan tidak merata & silau)
        local_bg = cv2.blur(gray_f, (41, 21))
        dark_map = np.clip(local_bg - gray_f, 0.0, 255.0)
        dark_smooth = cv2.blur(dark_map, (9, 5))

        sobel_y = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
        sy_smooth = cv2.blur(sobel_y, (11, 5))
        sy_max = float(np.max(sy_smooth)) + 1e-5

        eye_resp = dark_smooth * (0.35 + 0.65 * (sy_smooth / sy_max))

        # Mask kulit interior (erosi ringan 3px): mencegah sudut gelap di LUAR kepalan tangan / objek terpilih sebagai mata!
        skin_interior = cv2.erode(skin_mask, self._kernel_open, iterations=1) > 0
        eye_resp = np.where(skin_interior, eye_resp, 0.0)

        y_lo = 6
        y_hi = max(y_lo + 10, int(s_h * 0.72))
        x_lo = 10
        x_hi = max(x_lo + 10, s_w - 10)
        band = eye_resp[y_lo:y_hi, x_lo:x_hi]
        if band.size == 0:
            return []

        peak_max = float(np.max(band))
        if peak_max < 9.0:
            return []

        dilated = cv2.dilate(band, self._kernel_nms)
        is_peak = (band == dilated) & (band >= peak_max * 0.30)
        pys, pxs = np.nonzero(is_peak)
        if pys.size < 2:
            return []

        vals = band[pys, pxs]
        top_k = min(10, vals.size)
        order = np.argsort(vals)[::-1][:top_k]
        peaks = [(int(pxs[i] + x_lo), int(pys[i] + y_lo), float(vals[i])) for i in order]

        min_dx = max(44, int(min_size * 0.85))
        max_dx = int(s_w * 0.65)

        proposals: List[Tuple[Tuple[int, int, int, int], float]] = []
        seen_boxes: List[Tuple[int, int, int, int]] = []

        for i in range(len(peaks)):
            x1, y1, v1 = peaks[i]
            for j in range(i + 1, len(peaks)):
                x2, y2, v2 = peaks[j]
                if x2 < x1:
                    lx, ly, lv, rx, ry, rv = x2, y2, v2, x1, y1, v1
                else:
                    lx, ly, lv, rx, ry, rv = x1, y1, v1, x2, y2, v2

                dx = rx - lx
                if dx < min_dx or dx > max_dx:
                    continue
                if abs(ry - ly) > dx * 0.28:
                    continue
                if min(lv, rv) < max(lv, rv) * 0.34:
                    continue

                mid_x = 0.5 * (lx + rx)
                mid_y = 0.5 * (ly + ry)

                for iod_ratio in (0.38, 0.43):
                    est_w = int(np.clip(dx / iod_ratio, min_size, s_w))
                    est_h = int(np.clip(est_w * 1.18, min_size, s_h))
                    bx = int(round(mid_x - est_w * 0.50))
                    by = int(round(mid_y - est_h * 0.39))

                    bx1 = max(0, bx)
                    by1 = max(0, by)
                    bx2 = min(s_w, bx + est_w)
                    by2 = min(s_h, by + est_h)
                    bw = bx2 - bx1
                    bh = by2 - by1
                    if bw < min_size or bh < min_size:
                        continue

                    if any(
                        abs(bx1 - sx) <= 12 and abs(by1 - sy) <= 12 and abs(bw - sw) <= 16 and abs(bh - sh) <= 16
                        for sx, sy, sw, sh in seen_boxes
                    ):
                        continue
                    seen_boxes.append((bx1, by1, bw, bh))

                    sub_roi = skin_mask[by1:by2, bx1:bx2]
                    sub_fill = float(np.count_nonzero(sub_roi)) / float(max(1, sub_roi.size))
                    if sub_fill < 0.38:
                        continue
                    est_sol = min(0.92, max(0.60, sub_fill * 1.15))
                    proposals.append(((bx1, by1, bw, bh), est_sol))

                if len(proposals) >= 10:
                    return proposals

        return proposals

    def _evaluate_face_candidate(
        self,
        small_bgr: np.ndarray,
        small_gray: np.ndarray,
        small_ycrcb: np.ndarray,
        skin_mask: np.ndarray,
        box: Tuple[int, int, int, int],
        solidity: float,
        min_size: int,
    ) -> Tuple[float, float]:
        """
        Verifikasi struktur internal wajah (non-DL) adaptif jarak dekat:
        - Referensi kecerahan kulit lokal per-sisi (kiri & kanan terpisah -> tahan side-lighting)
        - Pencarian pita vertikal mata & mulut fleksibel (tahan poni tebal, dahi/dagu terpotong tepi)
        - Verifikasi mata berada di dalam area kulit + pemisahan pangkal hidung (anti-kepalan tangan & anti-rak tembok)
        - Tangan terbuka (5 jari) & telapak/kepalan tangan polos TETAP ditolak

        Mengembalikan: (score, best_eye_rel_y).
        """
        x, y, w, h = box
        img_h, img_w = small_gray.shape[:2]

        if w < min_size or h < min_size:
            return 0.0, 0.35

        touches_top = y <= 3
        touches_bottom = (y + h) >= (img_h - 3)
        touches_v_border = touches_top or touches_bottom
        is_closeup = (h >= img_h * 0.56) or (w >= img_w * 0.45)

        aspect = w / float(h)
        max_aspect = 1.58 if (touches_v_border or is_closeup) else 1.40
        if aspect < 0.52 or aspect > max_aspect:
            return 0.0, 0.35

        if solidity < 0.56:
            return 0.0, 0.35

        gray_roi = small_gray[y : y + h, x : x + w]
        bgr_roi = small_bgr[y : y + h, x : x + w]
        ycrcb_roi = small_ycrcb[y : y + h, x : x + w]
        mask_roi = skin_mask[y : y + h, x : x + w]
        if gray_roi.size == 0:
            return 0.0, 0.35

        fill_ratio = float(np.count_nonzero(mask_roi)) / float(mask_roi.size)
        min_fill = 0.38 if is_closeup else 0.44
        if fill_ratio < min_fill:
            return 0.0, 0.35

        # Gunakan INTER_AREA saat downscaling (wajah dekat) agar gradien Sobel bebas aliasing
        interp = cv2.INTER_AREA if (w > 48 or h > 60) else cv2.INTER_LINEAR
        roi_g = cv2.resize(gray_roi, (48, 60), interpolation=interp)
        roi_bgr = cv2.resize(bgr_roi, (48, 60), interpolation=interp)
        roi_ycrcb = cv2.resize(ycrcb_roi, (48, 60), interpolation=interp)
        roi_m = cv2.resize(mask_roi, (48, 60), interpolation=cv2.INTER_NEAREST) > 0

        # Sertakan kilau/glare layar (yang memiliki sedikit rona, bukan putih/abu tembok netral) saat cek kepadatan kulit
        cr_u = roi_ycrcb[:, :, 1].astype(np.int16)
        cb_u = roi_ycrcb[:, :, 2].astype(np.int16)
        chroma_dev = np.abs(cr_u - 128) + np.abs(cb_u - 128)
        glare_like = (
            (roi_g >= 200)
            & (cr_u >= 118)
            & (cr_u <= 148)
            & (cb_u >= 90)
            & (cb_u <= 148)
            & (chroma_dev >= 5)
        )
        eff_m = roi_m | glare_like

        # Cek kepadatan inti pipi-hidung-dahi (wajah padat kulit, jari penuh celah)
        core_skin_fill = float(np.mean(eff_m[14:44, 12:36]))
        if core_skin_fill < 0.62:
            return 0.0, 0.35

        top_skin_fill = float(np.mean(eff_m[4:22, 10:38]))
        if top_skin_fill < 0.36:
            return 0.0, 0.35

        ell = self._ELLIPSE_48x60_WIDE if (is_closeup or touches_v_border) else self._ELLIPSE_48x60

        # Referensi kecerahan kulit lokal per-sisi (persentil ke-75 cepat via np.partition pada piksel kulit)
        def _side_skin_ref(g_patch: np.ndarray, m_patch: np.ndarray) -> float:
            vals = g_patch[m_patch]
            if vals.size < 16:
                vals = g_patch.ravel()
            k75 = min(vals.size - 1, int(vals.size * 0.75))
            return float(np.partition(vals, k75)[k75])

        left_ref = _side_skin_ref(roi_g[6:44, 6:23], eff_m[6:44, 6:23])
        right_ref = _side_skin_ref(roi_g[6:44, 25:42], eff_m[6:44, 25:42])
        global_skin_ref = 0.5 * (left_ref + right_ref)

        # Pastikan tepi luar elips diisi kecerahan kulit agar batas luar oval kepalan tangan tidak menciptakan tepi palsu
        roi_g_ell = np.where(ell, roi_g, np.uint8(np.clip(global_skin_ref, 0, 255)))
        sobel_y = np.abs(cv2.Sobel(roi_g_ell, cv2.CV_32F, 0, 1, ksize=3)) * ell
        sobel_x = np.abs(cv2.Sobel(roi_g_ell, cv2.CV_32F, 1, 0, ksize=3)) * ell

        # --- 1 & 2. Pencarian Pita Vertikal Mata + Mulut Berjangkar (3 Pita) ---
        best_pair_combo = -1.0
        best_eye_score = 0.0
        best_mouth_score = 0.0
        best_eye_rel_y = 0.35

        for ey1, ey2, my1, my2, eye_rel_y, band_prior in self._EYE_BANDS:
            # Kedua wilayah mata harus berada di DALAM kulit wajah (menolak kotak kebesaran mengelilingi kepalan tangan!)
            left_skin_cov = float(np.mean(eff_m[ey1:ey2, 7:22]))
            right_skin_cov = float(np.mean(eff_m[ey1:ey2, 26:41]))
            if left_skin_cov < 0.55 or right_skin_cov < 0.55:
                continue

            eye_zone_sy = float(np.mean(sobel_y[ey1:ey2, 7:41]))
            eye_zone_sx = float(np.mean(sobel_x[ey1:ey2, 7:41])) + 1.0
            horiz_ratio = eye_zone_sy / eye_zone_sx
            if horiz_ratio < 0.58 and top_skin_fill < 0.78:
                continue

            # Ambil hanya piksel di dalam elips DAN kulit (bukan latar belakang gelap di pojok kotak)
            left_valid = ell[ey1:ey2, 7:22] & eff_m[ey1:ey2, 7:22]
            right_valid = ell[ey1:ey2, 26:41] & eff_m[ey1:ey2, 26:41]
            left_eye_vals = roi_g[ey1:ey2, 7:22][left_valid]
            right_eye_vals = roi_g[ey1:ey2, 26:41][right_valid]
            if left_eye_vals.size < 16 or right_eye_vals.size < 16:
                continue

            # Persentil ke-10 di zona mata kiri & kanan dibandingkan terhadap kulit sisinya sendiri
            k_l = max(0, int(left_eye_vals.size * 0.10))
            k_r = max(0, int(right_eye_vals.size * 0.10))
            left_q10 = float(np.partition(left_eye_vals, k_l)[k_l])
            right_q10 = float(np.partition(right_eye_vals, k_r)[k_r])
            left_dark = max(0.0, left_ref - left_q10)
            right_dark = max(0.0, right_ref - right_q10)

            dark_denom = max(24.0, min(40.0, global_skin_ref * 0.28))
            min_eye_dark = min(left_dark, right_dark)
            dark_balance = 1.0 - abs(left_dark - right_dark) / (max(left_dark, right_dark) + 22.0)
            eye_dark_score = float(np.clip(min_eye_dark / dark_denom, 0.0, 1.0)) * float(
                np.clip(dark_balance, 0.28, 1.0)
            )

            # Zona pipi tepat di bawah pita mata (tidak tumpang tindih dengan mulut)
            cy1 = min(46, ey2)
            cy2 = min(54, ey2 + 9)
            left_edge = float(np.mean(sobel_y[ey1:ey2, 7:22][left_valid]))
            right_edge = float(np.mean(sobel_y[ey1:ey2, 26:41][right_valid]))
            cheek_edge = float(np.mean(sobel_y[cy1:cy2, 12:36])) + 4.0
            min_eye_edge = min(left_edge, right_edge)
            eye_edge_ratio = min_eye_edge / cheek_edge
            edge_denom = max(12.0, min(20.0, global_skin_ref * 0.15))
            eye_edge_score = float(
                np.clip(
                    (min_eye_edge / edge_denom) * 0.55 + np.clip((eye_edge_ratio - 0.80) / 1.35, 0.0, 1.0) * 0.45,
                    0.0,
                    1.0,
                )
            )

            # Cek apakah zona mata berupa balok/rak horizontal penuh yang gelap menerus menembus pangkal hidung
            # (mata manusia dipisahkan pangkal hidung yang lebih terang daripada piksel tergelap kedua mata)
            bridge_vals = roi_g[ey1:ey2, 21:27].ravel()
            k_b = max(0, int(bridge_vals.size * 0.10))
            bridge_q10 = float(np.partition(bridge_vals, k_b)[k_b]) if bridge_vals.size > 0 else global_skin_ref
            is_flat_bar = (bridge_q10 <= max(left_q10, right_q10) + 5.0) and (min_eye_dark > 20.0)

            horiz_bonus = float(np.clip(horiz_ratio / 1.02, 0.48, 1.0))
            eye_pair_score = (0.55 * eye_dark_score + 0.45 * eye_edge_score) * horiz_bonus
            if eye_pair_score < 0.22:
                continue

            # --- 2. Verifikasi Keberadaan Bibir/Mulut Multi-Cue Berjangkar di Bawah Mata ---
            mouth_bgr = roi_bgr[my1:my2, 10:38]
            mouth_g = roi_g[my1:my2, 10:38]
            mouth_cr = roi_ycrcb[my1:my2, 10:38, 1].astype(np.float32)
            mouth_valid = ell[my1:my2, 10:38] & eff_m[my1:my2, 10:38]
            mouth_valid_cnt = int(np.count_nonzero(mouth_valid))
            if mouth_valid_cnt < 24:
                continue

            mb = mouth_bgr[:, :, 0].astype(np.float32)
            mg = mouth_bgr[:, :, 1].astype(np.float32)
            mr = mouth_bgr[:, :, 2].astype(np.float32)

            cheek_bgr = roi_bgr[cy1:cy2, 10:38]
            cheek_g_patch = roi_g[cy1:cy2, 10:38]
            cheek_bright = cheek_g_patch >= (global_skin_ref * 0.78)
            if int(np.count_nonzero(cheek_bright)) >= 12:
                cb_f = cheek_bgr[:, :, 0][cheek_bright].astype(np.float32)
                cg_f = cheek_bgr[:, :, 1][cheek_bright].astype(np.float32)
                cr_f = cheek_bgr[:, :, 2][cheek_bright].astype(np.float32)
                cheek_cr_mean = float(np.mean(roi_ycrcb[cy1:cy2, 10:38, 1][cheek_bright].astype(np.float32)))
                cheek_gray_local = float(np.mean(cheek_g_patch[cheek_bright]))
            else:
                cb_f = cheek_bgr[:, :, 0].astype(np.float32)
                cg_f = cheek_bgr[:, :, 1].astype(np.float32)
                cr_f = cheek_bgr[:, :, 2].astype(np.float32)
                cheek_cr_mean = float(np.mean(roi_ycrcb[cy1:cy2, 10:38, 1].astype(np.float32)))
                cheek_gray_local = float(np.mean(cheek_g_patch))
            cheek_red_idx = float(np.mean(cr_f - 0.5 * (cg_f + cb_f)))
            cheek_phue = float(np.mean((cr_f - cg_f) / (cr_f + cg_f + 1.0)))

            mouth_red_idx = mr - 0.5 * (mg + mb)
            mouth_phue = (mr - mg) / (mr + mg + 1.0)

            rgb_lip_mask = (
                mouth_valid
                & (mr >= 92.0) & (mr <= 255.0)
                & (mg >= 26.0) & (mg <= 172.0)
                & (mb >= 24.0) & (mb <= 172.0)
                & (mouth_red_idx > cheek_red_idx + 4.2)
            )
            phue_lip_mask = (
                mouth_valid
                & ((mouth_phue - cheek_phue) > 0.030)
                & ((mouth_cr - cheek_cr_mean) > 2.8)
            )
            lip_mask = rgb_lip_mask | phue_lip_mask

            lip_pixel_ratio = float(np.count_nonzero(lip_mask)) / float(mouth_valid_cnt)
            if lip_pixel_ratio <= 0.48:
                lip_color_score = float(np.clip(lip_pixel_ratio / 0.085, 0.0, 1.0))
            else:
                lip_color_score = float(np.clip(1.0 - (lip_pixel_ratio - 0.48) / 0.35, 0.15, 1.0))

            # Tolak objek balok/rak horizontal tembok tanpa rona bibir sama sekali
            if is_flat_bar and lip_color_score < 0.08:
                continue

            mouth_edge = float(np.mean(sobel_y[my1:my2, 10:38][mouth_valid]))
            mouth_vals = mouth_g[mouth_valid]
            k_m = max(0, int(mouth_vals.size * 0.10))
            mouth_ref = max(cheek_gray_local, global_skin_ref * 0.92)
            mouth_dark = max(0.0, mouth_ref - float(np.partition(mouth_vals, k_m)[k_m]))
            mouth_edge_score = float(np.clip(mouth_edge / max(11.5, edge_denom), 0.0, 1.0))
            mouth_dark_score = float(np.clip(mouth_dark / max(26.0, dark_denom * 1.08), 0.0, 1.0))

            mouth_score = 0.46 * lip_color_score + 0.54 * max(
                lip_color_score, 0.55 * mouth_edge_score + 0.45 * mouth_dark_score
            )
            if mouth_score < 0.14:
                continue

            combo = (0.62 * eye_pair_score + 0.38 * mouth_score) * band_prior
            if combo > best_pair_combo:
                best_pair_combo = combo
                best_eye_score = eye_pair_score
                best_mouth_score = mouth_score
                best_eye_rel_y = eye_rel_y

        if best_pair_combo < 0.0:
            return 0.0, 0.35

        # --- 3. Simetri Bilateral Kiri-Kanan (dinormalisasi rata-rata sisi agar tahan side-lighting) ---
        left_half = roi_g[:, :24].astype(np.float32)
        right_half = roi_g[:, 24:][:, ::-1].astype(np.float32)
        l_centered = left_half - float(np.mean(left_half))
        r_centered = right_half - float(np.mean(right_half))
        sym_diff = float(np.mean(np.abs(l_centered - r_centered))) / 255.0
        symmetry_score = float(np.clip(1.0 - sym_diff * 2.8, 0.0, 1.0))

        # --- 4. Skor Geometri & Prior Posisi ---
        target_aspect = 0.96 if (touches_v_border and is_closeup) else 0.82
        aspect_sigma = 0.34 if (touches_v_border or is_closeup) else 0.24
        aspect_score = float(np.exp(-((aspect - target_aspect) ** 2) / (2.0 * aspect_sigma ** 2)))
        solidity_score = float(np.clip((solidity - 0.56) / 0.32, 0.0, 1.0))
        fill_score = float(np.clip((fill_ratio - 0.38) / 0.38, 0.0, 1.0))

        cy = (y + h * 0.5) / float(img_h)
        cx = (x + w * 0.5) / float(img_w)
        center_dist = float(np.sqrt((cx - 0.5) ** 2 + ((cy - 0.48) * 1.05) ** 2))
        pos_score = float(np.clip(1.0 - center_dist * 0.72, 0.35, 1.0))

        # Penalti tepi bawah hanya untuk objek kecil (tangan masuk dari bawah), BUKAN wajah close-up
        bottom_penalty = 0.85 if (touches_bottom and (not is_closeup) and best_eye_score < 0.40) else 1.0

        # Penalti jika kotak menelan hampir seluruh frame (mis. tembok krem menyatu dengan wajah)
        full_frame_penalty = 0.82 if (w >= img_w * 0.92 and h >= img_h * 0.92) else 1.0

        structural_core = 0.52 * best_eye_score + 0.28 * best_mouth_score + 0.20 * symmetry_score
        geom_core = 0.36 * aspect_score + 0.32 * solidity_score + 0.20 * fill_score + 0.12 * pos_score

        total = float((0.72 * structural_core + 0.28 * geom_core) * bottom_penalty * full_frame_penalty)
        return total, best_eye_rel_y

    def _score_face_candidate(
        self,
        small_bgr: np.ndarray,
        small_gray: np.ndarray,
        small_ycrcb: np.ndarray,
        skin_mask: np.ndarray,
        box: Tuple[int, int, int, int],
        solidity: float,
        min_size: int,
    ) -> float:
        """Wrapper kompatibel untuk menghitung skor kandidat wajah (0.0 - 1.0)."""
        score, _ = self._evaluate_face_candidate(
            small_bgr, small_gray, small_ycrcb, skin_mask, box, solidity, min_size
        )
        return score

    @staticmethod
    def _align_forehead_box(
        small_gray: np.ndarray,
        box: Tuple[int, int, int, int],
        eye_rel_y: float,
    ) -> Tuple[int, int, int, int]:
        """
        Penyelarasan batas dahi berbasis posisi mata:
        Hanya aktif jika pita mata sangat tinggi (eye_rel_y < 0.25), kotak wajah terpendekkan
        secara vertikal (w/h >= 0.92), DAN area tepat di atas kotak adalah rambut/poni gelap
        (bukan tembok/latar terang), sehingga alis tidak terpotong tanpa melebarkan kotak ke latar.
        """
        x, y, w, h = box
        img_h = small_gray.shape[0]
        if eye_rel_y >= 0.25 or y <= 4 or (w / float(max(1, h))) < 0.92:
            return box

        # Verifikasi bahwa pita tepat di atas batas kulit memang rambut/poni gelap (bukan tembok terang)
        above_y1 = max(0, y - 10)
        above_x1 = max(0, x + int(w * 0.20))
        above_x2 = min(small_gray.shape[1], x + int(w * 0.80))
        above_patch = small_gray[above_y1:y, above_x1:above_x2]
        face_patch = small_gray[y : min(img_h, y + int(h * 0.55)), above_x1:above_x2]
        if above_patch.size < 16 or face_patch.size < 16:
            return box
        if float(np.mean(above_patch)) >= min(95.0, float(np.mean(face_patch)) * 0.65):
            return box

        eye_abs_y = y + eye_rel_y * h
        target_eye_rel = 0.34
        new_y_f = (eye_abs_y - target_eye_rel * (y + h)) / (1.0 - target_eye_rel)
        min_y = max(0, y - int(h * 0.26))
        new_y = max(min_y, min(y, int(round(new_y_f))))
        new_h = min(img_h - new_y, (y + h) - new_y)
        return (x, new_y, w, new_h)

    def _compute_iou_with_prev(self, fx: int, fy: int, fw: int, fh: int) -> float:
        if self._prev_box is None:
            return 0.0
        px, py, pw, ph = self._prev_box
        ix1 = max(float(fx), float(px))
        iy1 = max(float(fy), float(py))
        ix2 = min(float(fx + fw), float(px + pw))
        iy2 = min(float(fy + fh), float(py + ph))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = float(fw * fh) + float(pw * ph) - inter + 1e-6
        return float(inter / union)

    def _smooth_box(self, box: Optional[FaceBox], frame_h: int) -> Optional[FaceBox]:
        """
        Velocity-Adaptive EMA + Deadzone mikro-jitter:
        - Saat kepala diam (<1.5% ukuran wajah), kotak dikunci sangat stabil agar fitur mulut/alis tidak goyang.
        - Saat kepala bergerak cepat atau mendekat ke kamera, responsivitas (alpha) otomatis meningkat.
        """
        if box is None:
            if self._prev_box is not None and self._missed_count < self.max_missed_frames:
                self._missed_count += 1
                x, y, w, h = self._prev_box.astype(int)
                d_conf, d_stat = compute_distance_confidence(int(h), frame_h)
                return FaceBox(
                    x=int(x),
                    y=int(y),
                    w=int(w),
                    h=int(h),
                    score=0.45,
                    distance_confidence=d_conf,
                    distance_status=d_stat,
                )
            self._prev_box = None
            self._skin_stats = None
            return None

        was_missed = self._missed_count > 0
        self._missed_count = 0
        curr = np.array([box.x, box.y, box.w, box.h], dtype=np.float32)
        if self._prev_box is None:
            self._prev_box = curr
        else:
            delta = np.abs(curr - self._prev_box)
            ref_size = float(max(box.w, box.h, 1))
            max_rel_move = float(np.max(delta)) / ref_size
            pos_dist = float(np.linalg.norm(curr[:2] - self._prev_box[:2]))

            if pos_dist > ref_size * 0.85:
                self._prev_box = curr
            elif max_rel_move < 0.015 and not was_missed:
                # Mikro-jitter saat wajah diam: smoothing sangat halus (alpha ~ 0.08)
                a = 0.08
                self._prev_box = a * curr + (1.0 - a) * self._prev_box
            else:
                # Adaptif antara 0.16 (gerak pelan) hingga 0.65 (gerak cepat / mendekat cepat)
                speed_t = float(np.clip((max_rel_move - 0.015) / 0.14, 0.0, 1.0))
                a = float(np.clip(self.smoothing_alpha * 0.60 + speed_t * 0.45, 0.14, 0.65))
                if was_missed:
                    a = max(a, 0.58)
                self._prev_box = a * curr + (1.0 - a) * self._prev_box

        sx, sy, sw, sh = self._prev_box.astype(int)
        d_conf, d_stat = compute_distance_confidence(int(sh), frame_h)
        return FaceBox(
            x=int(sx),
            y=int(sy),
            w=int(sw),
            h=int(sh),
            score=box.score,
            distance_confidence=d_conf,
            distance_status=d_stat,
        )

    def _score_trials(
        self,
        frame: PreprocessedFrame,
        skin_mask: np.ndarray,
        box_trials: List[Tuple[Tuple[int, int, int, int], float]],
        min_small: int,
        use_temporal_smoothing: bool,
    ) -> Tuple[List[FaceBox], Optional[Tuple[int, int, int, int]], float]:
        s_h, _ = frame.small_gray.shape[:2]
        full_h, full_w = frame.bgr.shape[:2]
        inv_scale = 1.0 / frame.detect_scale

        candidates: List[FaceBox] = []
        best_small_box: Optional[Tuple[int, int, int, int]] = None
        best_raw_score = -1.0

        for trial_box, trial_sol in box_trials:
            tx, ty, tw, th = trial_box
            score, eye_rel_y = self._evaluate_face_candidate(
                frame.small_bgr,
                frame.small_gray,
                frame.small_ycrcb,
                skin_mask,
                (tx, ty, tw, th),
                trial_sol,
                min_small,
            )
            if score >= 0.42:
                ax, ay, aw, ah = self._align_forehead_box(frame.small_gray, (tx, ty, tw, th), eye_rel_y)

                fx = max(0, min(int(round(ax * inv_scale)), full_w - 1))
                fy = max(0, min(int(round(ay * inv_scale)), full_h - 1))
                fw = max(1, min(int(round(aw * inv_scale)), full_w - fx))
                fh = max(1, min(int(round(ah * inv_scale)), full_h - fy))

                total_score = score
                if use_temporal_smoothing and self._prev_box is not None:
                    iou = self._compute_iou_with_prev(fx, fy, fw, fh)
                    total_score += 0.12 * iou

                if total_score > best_raw_score:
                    best_raw_score = total_score
                    best_small_box = (ax, ay, aw, ah)

                d_conf, d_stat = compute_distance_confidence(fh, full_h)
                candidates.append(
                    FaceBox(
                        x=fx,
                        y=fy,
                        w=fw,
                        h=fh,
                        score=total_score,
                        distance_confidence=d_conf,
                        distance_status=d_stat,
                    )
                )

        candidates.sort(key=lambda b: b.score, reverse=True)
        return candidates, best_small_box, best_raw_score

    def _collect_candidates_from_mask(
        self,
        frame: PreprocessedFrame,
        skin_mask: np.ndarray,
        min_small: int,
        use_temporal_smoothing: bool,
        allow_structural_fallback: bool = True,
    ) -> Tuple[List[FaceBox], Optional[Tuple[int, int, int, int]], float]:
        """Menghasilkan dan menilai kandidat wajah dari satu skin_mask (+ fallback struktural bila diperlukan)."""
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        s_h, s_w = frame.small_gray.shape[:2]
        full_h, full_w = frame.bgr.shape[:2]
        min_area = max(min_small * min_small * 0.55, s_w * s_h * 0.008)

        box_trials: List[Tuple[Tuple[int, int, int, int], float]] = []
        deferred_large_blobs: List[Tuple[int, int, int, int]] = []
        valid_rects: List[Tuple[int, int, int, int]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            hull = cv2.convexHull(cnt)
            raw_solidity = float(area / (cv2.contourArea(hull) + 1e-6))

            raw_x, raw_y, raw_w, raw_h = cv2.boundingRect(cnt)
            raw_aspect = raw_w / float(max(1, raw_h))
            valid_rects.append((raw_x, raw_y, raw_w, raw_h))

            # Izinkan kontur solidity >= 0.36 masuk pemisahan leher/bahu terlebih dahulu
            # (wajah dekat + leher + bahu berbentuk jam pasir memiliki raw_solidity rendah sebelum dipotong!)
            if raw_solidity >= 0.36:
                sx, sy, sw, sh = self._separate_head_from_neck(
                    skin_mask, raw_x, raw_y, raw_w, raw_h, min_small, s_h
                )
                sx = max(0, min(sx, s_w - 1))
                sy = max(0, min(sy, s_h - 1))
                sw = min(sw, s_w - sx)
                sh = min(sh, s_h - sy)

                if (sx, sy, sw, sh) != (raw_x, raw_y, raw_w, raw_h):
                    head_sol = self._compute_local_solidity(skin_mask, sx, sy, sw, sh)
                else:
                    head_sol = raw_solidity

                if head_sol >= 0.56:
                    box_trials.append(((sx, sy, sw, sh), head_sol))

            # Pecah segera jika blob terlalu lebar (wajah menyentuh tangan/tembok);
            # untuk blob besar namun proporsional (wajah close-up tunggal), tunda Distance Transform kecuali skor utama rendah
            if raw_aspect > 1.28:
                for sub_b in self._extract_subboxes_from_merged_blob(
                    skin_mask, raw_x, raw_y, raw_w, raw_h, min_small
                ):
                    sub_x, sub_y, sub_w, sub_h = sub_b
                    sub_roi = skin_mask[sub_y : sub_y + sub_h, sub_x : sub_x + sub_w]
                    sub_fill = float(np.count_nonzero(sub_roi)) / float(max(1, sub_roi.size))
                    local_sol = min(0.92, max(0.60, sub_fill * 1.15))
                    box_trials.append((sub_b, local_sol))
            elif area > s_w * s_h * 0.34:
                deferred_large_blobs.append((raw_x, raw_y, raw_w, raw_h))

        # Gabungkan pasangan kontur vertikal (dahi di atas + pipi/dagu di bawah) yang terbelah oleh
        # bingkai kacamata tebal atau pita silau horizontal pada jarak dekat
        if len(valid_rects) >= 2:
            for i in range(len(valid_rects)):
                ax, ay, aw, ah = valid_rects[i]
                for j in range(i + 1, len(valid_rects)):
                    bx, by, bw, bh = valid_rects[j]
                    if by < ay:
                        tx, ty, tw, th = bx, by, bw, bh
                        lx, ly, lw, lh = ax, ay, aw, ah
                    else:
                        tx, ty, tw, th = ax, ay, aw, ah
                        lx, ly, lw, lh = bx, by, bw, bh
                    v_gap = ly - (ty + th)
                    if v_gap < 0 or v_gap > 36:
                        continue
                    inter_x = min(tx + tw, lx + lw) - max(tx, lx)
                    if inter_x <= 0 or (inter_x / float(max(1, min(tw, lw)))) < 0.50:
                        continue
                    mx1 = min(tx, lx)
                    my1 = ty
                    mx2 = max(tx + tw, lx + lw)
                    my2 = max(ty + th, ly + lh)
                    mw = mx2 - mx1
                    mh = my2 - my1
                    sx, sy, sw, sh = self._separate_head_from_neck(
                        skin_mask, mx1, my1, mw, mh, min_small, s_h
                    )
                    sub_roi = skin_mask[sy : sy + sh, sx : sx + sw]
                    sub_fill = float(np.count_nonzero(sub_roi)) / float(max(1, sub_roi.size))
                    if sub_fill >= 0.38:
                        box_trials.append(((sx, sy, sw, sh), min(0.90, max(0.64, sub_fill * 1.25))))

        candidates, best_small_box, best_raw_score = self._score_trials(
            frame, skin_mask, box_trials, min_small, use_temporal_smoothing
        )

        best_swallows_frame = bool(
            candidates and candidates[0].w >= full_w * 0.90 and candidates[0].h >= full_h * 0.90
        )

        # Jalankan Distance Transform pada blob besar yang ditunda HANYA jika kandidat utama lemah atau menelan layar
        if deferred_large_blobs and ((not candidates) or best_raw_score < 0.68 or best_swallows_frame):
            extra_trials: List[Tuple[Tuple[int, int, int, int], float]] = []
            for rx, ry, rw, rh in deferred_large_blobs:
                for sub_b in self._extract_subboxes_from_merged_blob(skin_mask, rx, ry, rw, rh, min_small):
                    sub_x, sub_y, sub_w, sub_h = sub_b
                    sub_roi = skin_mask[sub_y : sub_y + sub_h, sub_x : sub_x + sub_w]
                    sub_fill = float(np.count_nonzero(sub_roi)) / float(max(1, sub_roi.size))
                    local_sol = min(0.92, max(0.60, sub_fill * 1.15))
                    extra_trials.append((sub_b, local_sol))
            if extra_trials:
                e_cands, e_box, e_score = self._score_trials(
                    frame, skin_mask, extra_trials, min_small, use_temporal_smoothing
                )
                if e_cands:
                    candidates.extend(e_cands)
                    candidates.sort(key=lambda b: b.score, reverse=True)
                    if e_score > best_raw_score:
                        best_raw_score = e_score
                        best_small_box = e_box
                    best_swallows_frame = bool(
                        candidates[0].w >= full_w * 0.90 and candidates[0].h >= full_h * 0.90
                    )
        if allow_structural_fallback and ((not candidates) or best_raw_score < 0.50 or best_swallows_frame):
            struct_trials = self._find_closeup_structural_candidates(frame.small_gray, skin_mask, min_small)
            if struct_trials:
                s_cands, s_box, s_score = self._score_trials(
                    frame, skin_mask, struct_trials, min_small, use_temporal_smoothing
                )
                if s_cands:
                    candidates.extend(s_cands)
                    candidates.sort(key=lambda b: b.score, reverse=True)
                    if s_score > best_raw_score:
                        best_raw_score = s_score
                        best_small_box = s_box

        return candidates, best_small_box, best_raw_score

    def detect(
        self, frame: PreprocessedFrame, use_temporal_smoothing: bool = True
    ) -> Tuple[Optional[FaceBox], np.ndarray, List[FaceBox]]:
        """
        Mendeteksi wajah utama pada frame dengan strategi multi-pass adaptif jarak dekat:
        - Pass 1: Mask kulit presisi (+ statistik kulit adaptif saat tracking).
        - Pass 1b (jika adaptive gagal saat wajah mendekat/cahaya berubah): Mask kulit non-adaptif.
        - Pass 2 (jika masih gagal): Mask kulit relaksasi anti-glare + pencari struktural pasangan mata close-up.

        Mengembalikan: (best_face_fullres, skin_mask_small, all_candidates_fullres).
        """
        full_h = frame.bgr.shape[0]
        min_small = max(24, int(self.min_face_size * frame.detect_scale))
        used_fallback = False

        # --- Pass 1: Mask kulit presisi ---
        skin_mask = self.build_skin_mask(frame, use_adaptive=use_temporal_smoothing, relaxed=False)
        candidates, best_small_box, _ = self._collect_candidates_from_mask(
            frame, skin_mask, min_small, use_temporal_smoothing, allow_structural_fallback=True
        )

        # --- Pass 1b: Jika tracking adaptif gagal (mis. pengguna mendekat ke layar -> warna/cahaya bergeser),
        # ulangi segera tanpa filter adaptif lama ---
        if not candidates and use_temporal_smoothing and self._skin_stats is not None:
            unadapted_mask = self.build_skin_mask(frame, use_adaptive=False, relaxed=False)
            cands_un, box_un, _ = self._collect_candidates_from_mask(
                frame, unadapted_mask, min_small, use_temporal_smoothing, allow_structural_fallback=True
            )
            if cands_un:
                candidates = cands_un
                best_small_box = box_un
                skin_mask = unadapted_mask
                used_fallback = True

        # --- Pass 2: Fallback khusus jarak dekat / silau layar / overexposure / poni tebal ---
        if not candidates:
            relaxed_mask = self.build_skin_mask(frame, use_adaptive=False, relaxed=True)
            cands_rel, box_rel, _ = self._collect_candidates_from_mask(
                frame, relaxed_mask, min_small, use_temporal_smoothing, allow_structural_fallback=True
            )
            if cands_rel:
                candidates = cands_rel
                best_small_box = box_rel
                skin_mask = relaxed_mask
                used_fallback = True

        best = candidates[0] if candidates else None

        if use_temporal_smoothing and best is not None and best_small_box is not None:
            self._update_skin_stats(frame, best_small_box, fast_adapt=used_fallback)

        if use_temporal_smoothing:
            best = self._smooth_box(best, full_h)

        return best, skin_mask, candidates
