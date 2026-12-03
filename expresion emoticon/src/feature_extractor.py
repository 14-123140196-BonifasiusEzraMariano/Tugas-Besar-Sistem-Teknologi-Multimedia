r"""
Modul Ekstraksi Fitur Ekspresi Wajah Berbasis Pengolahan Citra Digital (Dioptimasi Akurasi & Real-Time).

Teknik Sistem Teknologi Multimedia yang diterapkan (100% Tanpa Deep Learning):
1. Normalisasi Spasial ROI Wajah ke ukuran kanonik (160 x 200 piksel) + CLAHE lokal +
   Pelurusan sudut miring kepala ringan (Affine Roll Alignment berbasis pasangan mata).
2. Proyeksi Integral Intensitas & Gradien Sobel (Sobel-X & Sobel-Y) pada
   ROI Mata, Alis, dan Glabella (antar-alis) dengan jendela pencarian alis adaptif terhadap bukaan mata:
   - Jarak alis ke mata (brow_eye_gap)
   - Kemiringan sudut alis dalam vs luar (brow_inner_drop: \ / marah vs / \ sedih)
   - Keterbukaan mata (eye_openness)
   - Energi kerutan vertikal antar-alis via |Sobel-X| (glabella_furrow)
3. Segmentasi Mulut Multi-Cue Invarian Pencahayaan (berjangkar pada garis mata):
   - Normalized Pseudo-Hue (R - G) / (R + G) relatif terhadap kulit pipi peri-oral
   - Filter RGB Bibir + Kontras Merah Relatif
   - MouthMap Chrominance (Hsu et al., YCrCb)
   - Kanal kemerahan CIELAB (a*)
   - Kegelapan rongga & gradien Sobel-Y ber-taper tepi (menolak lubang hidung & bayangan dagu)
   - Penggabungan komponen bibir atas-bawah berbasis deteksi gigi (Teeth-Aware Lip Merging)
4. Regresi Parabola Kuadratik Terbobot (Weighted Quadratic Fitting y = a*u^2 + b*u + c)
   pada kurva ganda (centroid bibir + garis celah bibir/commissure) untuk kelengkungan senyum/cemberut.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .face_detector import FaceBox
from .preprocessing import PreprocessedFrame


@dataclass
class FacialFeatures:
    """Vektor fitur geometris & fotometris wajah hasil pengolahan citra klasik."""

    smile_curvature: float       # Positif = senyum (ujung naik), Negatif = cemberut (ujung turun)
    mouth_width_ratio: float     # Lebar mulut / lebar wajah
    mouth_openness: float        # Rasio bukaan vertikal rongga mulut (tinggi / lebar & luas)
    mouth_height_ratio: float    # Tinggi mulut / tinggi wajah
    teeth_ratio: float           # Proporsi piksel terang (gigi) di area mulut
    brow_eye_gap: float          # Jarak vertikal alis ke mata (ternormalisasi tinggi wajah)
    brow_inner_drop: float       # Positif = alis menukik ke tengah (marah), Negatif = alis naik di tengah (sedih)
    eye_openness: float          # Keterbukaan vertikal mata (ternormalisasi)
    glabella_furrow: float       # Energi gradien vertikal |Sobel-X| di antara kedua alis


@dataclass
class FeatureDebugMaps:
    """Peta visualisasi tahap pengolahan citra untuk mode Pipeline Inspector."""

    face_roi_bgr: np.ndarray
    sobel_edge_bgr: np.ndarray
    mouth_map_bgr: np.ndarray
    mouth_curve_points: Optional[np.ndarray] = None


def _smooth_1d(arr: np.ndarray, ksize: int = 5) -> np.ndarray:
    if arr.size < ksize:
        return arr
    pad = ksize // 2
    padded = np.pad(arr, (pad, ksize - 1 - pad), mode="edge")
    kernel = np.ones(ksize, dtype=np.float32) / float(ksize)
    return np.convolve(padded, kernel, mode="valid")


class ClassicalFeatureExtractor:
    """Ekstraktor fitur ekspresi wajah berbasis pengolahan citra klasik (dioptimasi)."""

    CANON_W = 160
    CANON_H = 200
    MOUTH_ROI_H = 74
    MOUTH_X1, MOUTH_X2 = 24, 136

    def __init__(self, clahe_clip: float = 2.2, clahe_grid: tuple[int, int] = (4, 4)):
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)

        # Pre-komputasi kernel morfologi, prior spasial & border-taper mulut (ukuran tetap 74 x 112)
        rh = self.MOUTH_ROI_H
        rw = self.MOUTH_X2 - self.MOUTH_X1
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        spatial_prior = np.exp(-(((xx - rw * 0.5) / (rw * 0.43)) ** 2 + ((yy - rh * 0.48) / (rh * 0.40)) ** 2))
        self._mouth_weight = (0.30 + 0.70 * spatial_prior).astype(np.float32)
        self._mouth_row_idx = np.arange(rh, dtype=np.float32)[:, None]

        # Taper vertikal untuk darkness & sobel-Y: meredam lubang hidung (baris atas) & bayangan dagu (baris bawah)
        y_norm = yy / float(max(1, rh - 1))
        top_taper = np.clip((y_norm - 0.04) / 0.16, 0.15, 1.0)
        bot_taper = np.clip((0.96 - y_norm) / 0.16, 0.15, 1.0)
        self._mouth_border_taper = (top_taper * bot_taper).astype(np.float32)

        self._mouth_kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3))
        self._mouth_kernel_open = np.ones((3, 3), np.uint8)
        self._teeth_bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 11))

        # Prior vertikal mata untuk pita y = 44..98
        ys_band = np.arange(44, 98, dtype=np.float32)
        self._eye_prior = (0.45 + 0.55 * np.exp(-((ys_band - 71.0) ** 2) / (2.0 * 16.0 ** 2))).astype(np.float32)

    def extract(
        self, frame: PreprocessedFrame, face: FaceBox, build_debug: bool = True
    ) -> Tuple[FacialFeatures, Optional[FeatureDebugMaps]]:
        x, y, w, h = face.as_tuple
        img_h, img_w = frame.bgr.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)

        # Crop & resize ROI wajah SATU kali, lalu terapkan White Balance LUT hanya pada 160x200
        face_raw = cv2.resize(
            frame.bgr[y1:y2, x1:x2], (self.CANON_W, self.CANON_H), interpolation=cv2.INTER_LINEAR
        )
        face_bgr = cv2.LUT(face_raw, frame.wb_lut)
        face_ycrcb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
        face_gray = self._clahe.apply(face_ycrcb[:, :, 0])

        # --- 1. Ekstraksi Fitur Mata, Alis & Glabella (+ deteksi kemiringan kepala ringan) ---
        eye_metrics, sobel_vis = self._analyze_eyes_and_brows(face_gray, build_debug=False)

        # Pelurusan rotasi kepala (Affine Roll Alignment) hanya jika kepala benar-benar miring (~5.5°..16°)
        # dengan kepercayaan mata kuat agar jitter 1-4px tidak mengaktifkan/mematikan rotasi acak
        dy_eyes = eye_metrics["right_eye_y"] - eye_metrics["left_eye_y"]
        if 6.0 <= abs(dy_eyes) <= 18.0 and eye_metrics["eye_confidence"] >= 0.45:
            angle_deg = float(np.degrees(np.arctan2(dy_eyes, 62.0)))
            angle_deg = float(np.clip(angle_deg, -16.0, 16.0))
            eye_mid_y = 0.5 * (eye_metrics["left_eye_y"] + eye_metrics["right_eye_y"])
            rot_m = cv2.getRotationMatrix2D((self.CANON_W * 0.5, eye_mid_y), angle_deg, 1.0)
            face_bgr = cv2.warpAffine(
                face_bgr,
                rot_m,
                (self.CANON_W, self.CANON_H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            face_ycrcb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
            face_gray = self._clahe.apply(face_ycrcb[:, :, 0])
            eye_metrics, sobel_vis = self._analyze_eyes_and_brows(face_gray, build_debug=build_debug)
        elif build_debug:
            eye_metrics, sobel_vis = self._analyze_eyes_and_brows(face_gray, build_debug=True)

        # --- 2. Tentukan jendela ROI Mulut adaptif berdasarkan posisi vertikal mata ---
        eye_mid_y = 0.5 * (eye_metrics["left_eye_y"] + eye_metrics["right_eye_y"])
        # Secara antropometris, pusat mulut berada ~76px di bawah garis mata pada kanon 200px
        est_mouth_cy = int(round(eye_mid_y + 76.0))
        mouth_y1 = int(np.clip(est_mouth_cy - 36, 108, self.CANON_H - self.MOUTH_ROI_H - 4))
        mouth_y2 = mouth_y1 + self.MOUTH_ROI_H

        # CIELAB dikonversi hanya pada bagian pipi + mulut (super cepat)
        lab_y1 = max(84, mouth_y1 - 24)
        lower_lab = cv2.cvtColor(face_bgr[lab_y1:mouth_y2, :], cv2.COLOR_BGR2LAB)

        # --- 3. Ekstraksi Fitur Mulut Multi-Cue ---
        mouth_metrics, mouth_map_bgr, curve_pts = self._analyze_mouth(
            face_gray,
            face_ycrcb,
            lower_lab,
            lab_y1,
            face_bgr,
            mouth_y1,
            mouth_y2,
            build_debug=build_debug,
        )

        features = FacialFeatures(
            smile_curvature=mouth_metrics["smile_curvature"],
            mouth_width_ratio=mouth_metrics["mouth_width_ratio"],
            mouth_openness=mouth_metrics["mouth_openness"],
            mouth_height_ratio=mouth_metrics["mouth_height_ratio"],
            teeth_ratio=mouth_metrics["teeth_ratio"],
            brow_eye_gap=eye_metrics["brow_eye_gap"],
            brow_inner_drop=eye_metrics["brow_inner_drop"],
            eye_openness=eye_metrics["eye_openness"],
            glabella_furrow=eye_metrics["glabella_furrow"],
        )

        debug_maps: Optional[FeatureDebugMaps] = None
        if build_debug:
            annotated_face = face_bgr.copy()
            cv2.rectangle(annotated_face, (24, 28), (74, 102), (255, 200, 50), 1)
            cv2.rectangle(annotated_face, (86, 28), (136, 102), (255, 200, 50), 1)
            cv2.rectangle(annotated_face, (70, 30), (90, 68), (0, 140, 255), 1)
            cv2.rectangle(annotated_face, (self.MOUTH_X1, mouth_y1), (self.MOUTH_X2, mouth_y2), (80, 240, 120), 1)

            if curve_pts is not None and len(curve_pts) >= 2:
                pts_global = curve_pts.copy()
                pts_global[:, 0] += self.MOUTH_X1
                pts_global[:, 1] += mouth_y1
                cv2.polylines(annotated_face, [pts_global.astype(np.int32)], False, (0, 255, 255), 2)

            debug_maps = FeatureDebugMaps(
                face_roi_bgr=annotated_face,
                sobel_edge_bgr=sobel_vis,
                mouth_map_bgr=mouth_map_bgr,
                mouth_curve_points=curve_pts,
            )

        return features, debug_maps

    def _merge_lip_contours(
        self,
        contours: List[np.ndarray],
        lip_color_map: np.ndarray,
        rh: int,
        rw: int,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Memilih kontur mulut utama (anti-lubang hidung & anti-bayangan dagu), lalu menggabungkan
        komponen bibir atas & bawah yang terpisah oleh celah gigi terang saat tersenyum lebar.
        Mengembalikan (clean_mask_u8, merged_contour).
        """
        scored: List[Tuple[float, np.ndarray, Tuple[int, int, int, int]]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 30.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx = bx + bw * 0.5
            cy = by + bh * 0.5

            # Penalti kuat untuk kandidat yang menempel ekstrem di tepi atas (lubang hidung)
            top_edge_pen = 0.25 if (by <= 2 and bh < 18) else 1.0

            # Hitung dukungan warna bibir di dalam kotak kontur
            lip_patch = lip_color_map[by : by + bh, bx : bx + bw]
            lip_support = float(np.mean(lip_patch)) if lip_patch.size > 0 else 0.0

            # Penalti bayangan dagu: menempel tepi bawah dan minim warna merah bibir
            bot_edge_pen = 0.28 if (by + bh >= rh - 2 and lip_support < 0.22) else 1.0

            dist_penalty = np.sqrt(((cx - rw * 0.5) / rw) ** 2 + ((cy - rh * 0.48) / rh) ** 2)
            aspect_plaus = 1.0 if (0.16 <= bh / float(max(1, bw)) <= 1.35) else 0.55

            cnt_score = (
                area
                * max(0.18, 1.0 - dist_penalty * 1.15)
                * (0.40 + 0.60 * float(np.clip(lip_support * 2.5, 0.0, 1.0)))
                * top_edge_pen
                * bot_edge_pen
                * aspect_plaus
            )
            scored.append((cnt_score, cnt, (bx, by, bw, bh)))

        if not scored:
            return None, None

        scored.sort(key=lambda item: item[0], reverse=True)
        _, best_cnt, (bx0, by0, bw0, bh0) = scored[0]

        clean_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.drawContours(clean_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

        # Cek apakah ada komponen pasangan bibir (atas/bawah) yang terpisah oleh celah gigi terang
        merged_any = False
        for _, other_cnt, (ox, oy, ow, oh) in scored[1:4]:
            # Cek tumpang tindih horizontal
            inter_x = min(bx0 + bw0, ox + ow) - max(bx0, ox)
            min_w = max(1, min(bw0, ow))
            if inter_x / float(min_w) < 0.35:
                continue
            # Cek jarak vertikal kecil antar komponen (<= 16px) dan tetap di dalam zona mulut
            v_gap = max(0, max(by0 - (oy + oh), oy - (by0 + bh0)))
            if v_gap > 16:
                continue
            # Pastikan bukan lubang hidung di tepi atas atau bayangan dagu di tepi bawah
            if oy <= 2 or (oy + oh) >= rh - 2:
                continue
            # Gabungkan kontur dan isi ruang di antara keduanya (gigi/rongga)
            cv2.drawContours(clean_mask, [other_cnt], -1, 255, thickness=cv2.FILLED)
            merged_any = True

        if merged_any:
            clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self._teeth_bridge_kernel, iterations=1)
            # Ambil kembali kontur luar terbesar yang sudah tersambung & terisi
            m_cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if m_cnts:
                best_cnt = max(m_cnts, key=cv2.contourArea)
                clean_mask.fill(0)
                cv2.drawContours(clean_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

        return clean_mask, best_cnt

    def _analyze_mouth(
        self,
        face_gray: np.ndarray,
        face_ycrcb: np.ndarray,
        lower_lab: np.ndarray,
        lab_y1: int,
        face_bgr: np.ndarray,
        my1: int,
        my2: int,
        build_debug: bool = True,
    ) -> Tuple[Dict[str, float], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Segmentasi & analisis geometri mulut invarian pencahayaan:
        1. Normalized Pseudo-Hue (R-G)/(R+G) relatif pipi peri-oral
        2. Filter RGB Bibir + Kontras Merah Relatif
        3. Hsu et al. MouthMap (YCrCb)
        4. Kanal kemerahan CIELAB (a*)
        5. Peta kegelapan rongga/garis bibir & Sobel-Y ber-taper tepi + Teeth-Aware Merging
        6. Regresi Parabola Kuadratik Terbobot pada kurva ganda (centroid + celah bibir)
        """
        mx1, mx2 = self.MOUTH_X1, self.MOUTH_X2
        roi_gray = face_gray[my1:my2, mx1:mx2]
        roi_ycrcb = face_ycrcb[my1:my2, mx1:mx2]
        roi_bgr = face_bgr[my1:my2, mx1:mx2]
        roi_lab_a = lower_lab[my1 - lab_y1 : my2 - lab_y1, mx1:mx2, 1].astype(np.float32)
        rh, rw = roi_gray.shape[:2]

        # Referensi kulit pipi peri-oral kiri & kanan (menghindari ujung/lubang hidung di tengah!)
        ref_y1 = max(lab_y1, my1 - 22)
        ref_y2 = min(my2 - 12, my1 + 14)
        cheek_l_bgr = face_bgr[ref_y1:ref_y2, 14:40]
        cheek_r_bgr = face_bgr[ref_y1:ref_y2, 120:146]
        cheek_bgr = np.concatenate([cheek_l_bgr.reshape(-1, 3), cheek_r_bgr.reshape(-1, 3)], axis=0).astype(np.float32)

        cb_ref = cheek_bgr[:, 0]
        cg_ref = cheek_bgr[:, 1]
        cr_ref = cheek_bgr[:, 2]
        cheek_red_idx = float(np.median(cr_ref - 0.5 * (cg_ref + cb_ref)))
        cheek_phue = float(np.median((cr_ref - cg_ref) / (cr_ref + cg_ref + 1.0)))

        cheek_l_a = lower_lab[ref_y1 - lab_y1 : ref_y2 - lab_y1, 14:40, 1]
        cheek_r_a = lower_lab[ref_y1 - lab_y1 : ref_y2 - lab_y1, 120:146, 1]
        cheek_a = float(np.median(np.concatenate([cheek_l_a.ravel(), cheek_r_a.ravel()])))

        cheek_l_g = face_gray[ref_y1:ref_y2, 14:40]
        cheek_r_g = face_gray[ref_y1:ref_y2, 120:146]
        cheek_gray = float(np.median(np.concatenate([cheek_l_g.ravel(), cheek_r_g.ravel()])))

        # --- 1. Normalized Pseudo-Hue (Invarian Kecerahan Pencahayaan) ---
        b_ch = roi_bgr[:, :, 0].astype(np.float32)
        g_ch = roi_bgr[:, :, 1].astype(np.float32)
        r_ch = roi_bgr[:, :, 2].astype(np.float32)

        phue = (r_ch - g_ch) / (r_ch + g_ch + 1.0)
        phue_map = np.clip((phue - cheek_phue - 0.005) * (1.0 / 0.085), 0.0, 1.0)

        # --- 2. Filter Warna RGB Bibir (dengan transisi lunak untuk pencahayaan redup/terang) ---
        r_mem = np.clip((r_ch - 82.0) * (1.0 / 24.0), 0.0, 1.0)
        g_mem = np.minimum(
            np.clip((g_ch - 18.0) * (1.0 / 20.0), 0.0, 1.0),
            np.clip((180.0 - g_ch) * (1.0 / 22.0), 0.0, 1.0),
        )
        b_mem = np.minimum(
            np.clip((b_ch - 16.0) * (1.0 / 20.0), 0.0, 1.0),
            np.clip((178.0 - b_ch) * (1.0 / 22.0), 0.0, 1.0),
        )
        rgb_range_mem = r_mem * g_mem * b_mem

        mouth_red_idx = r_ch - 0.5 * (g_ch + b_ch)
        red_contrast = np.clip((mouth_red_idx - cheek_red_idx + 2.0) * (1.0 / 22.0), 0.0, 1.0)
        strict_rgb_lip = (
            (r_ch >= 105.0) & (r_ch <= 255.0)
            & (g_ch >= 30.0) & (g_ch <= 165.0)
            & (b_ch >= 28.0) & (b_ch <= 165.0)
        ).astype(np.float32)
        rgb_lip_map = np.clip(
            rgb_range_mem * (0.25 + 0.75 * red_contrast) + 0.14 * strict_rgb_lip * red_contrast, 0.0, 1.0
        )

        # --- 3. Hsu et al. MouthMap pada YCrCb ---
        cr = roi_ycrcb[:, :, 1].astype(np.float32) * (1.0 / 255.0)
        cb = roi_ycrcb[:, :, 2].astype(np.float32) * (1.0 / 255.0)
        cr_sq = cr * cr
        cr_over_cb = cr / (cb + 1e-4)
        eta = 0.95 * (float(np.mean(cr_sq)) / (float(np.mean(cr_over_cb)) + 1e-4))
        mouth_map = cr_sq * np.maximum(0.0, cr_sq - eta * cr_over_cb)
        mm_max = float(np.max(mouth_map))
        if mm_max > 1e-6:
            mouth_map *= 1.0 / mm_max

        # --- 4. Kemerahan CIELAB (a*) relatif terhadap pipi peri-oral ---
        redness_lab = np.clip((roi_lab_a - cheek_a) * (1.0 / 20.0), 0.0, 1.0)

        # --- 5. Kegelapan rongga/garis bibir & gradien Sobel-Y (ber-taper anti-nostril & anti-dagu) ---
        darkness = np.clip((cheek_gray - roi_gray.astype(np.float32)) / max(40.0, cheek_gray * 0.52), 0.0, 1.0)
        sobel_y = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3))
        sobel_y_norm = sobel_y * (1.0 / (float(np.max(sobel_y)) + 1e-5))

        lip_color_map = (
            0.34 * phue_map
            + 0.30 * rgb_lip_map
            + 0.20 * mouth_map
            + 0.16 * redness_lab
        )

        weighted_map = (
            0.62 * lip_color_map
            + 0.28 * darkness * self._mouth_border_taper
            + 0.10 * sobel_y_norm * self._mouth_border_taper
        ) * self._mouth_weight

        # Normalisasi pakai persentil ke-99 agar 1 piksel noise/silau tidak menggeser threshold mulut antar-frame
        flat_w = weighted_map.ravel()
        k99 = min(flat_w.size - 1, int(flat_w.size * 0.99))
        w_ref = max(float(np.partition(flat_w, k99)[k99]), 0.25)
        map_u8 = np.clip(weighted_map * (255.0 / w_ref), 0, 255).astype(np.uint8)
        map_blur = cv2.GaussianBlur(map_u8, (5, 5), 0)

        otsu_val, _ = cv2.threshold(map_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        flat_m = map_blur.ravel()
        k78 = int(flat_m.size * 0.78)
        pct_val = float(np.partition(flat_m, k78)[k78])
        thresh_val = max(int(otsu_val), int(pct_val * 0.90), 62)
        _, mouth_bin = cv2.threshold(map_blur, thresh_val, 255, cv2.THRESH_BINARY)

        # Deteksi gigi terang yang diapit piksel bibir agar senyum bergigi tidak terbelah menjadi 2 kontur
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        teeth_cand = (
            (roi_hsv[:, :, 2] > max(135, int(cheek_gray * 1.02)))
            & (roi_hsv[:, :, 1] < 68)
        ).astype(np.uint8) * 255
        # Batasi hanya pada zona tengah mulut dan yang berdekatan vertikal dengan bibir
        teeth_cand[:10, :] = 0
        teeth_cand[rh - 10 :, :] = 0
        teeth_cand[:, :12] = 0
        teeth_cand[:, rw - 12 :] = 0
        lip_dilated = cv2.dilate(mouth_bin, self._teeth_bridge_kernel, iterations=1)
        gated_teeth = cv2.bitwise_and(teeth_cand, lip_dilated)
        mouth_bin = cv2.bitwise_or(mouth_bin, gated_teeth)

        mouth_bin = cv2.morphologyEx(mouth_bin, cv2.MORPH_CLOSE, self._mouth_kernel_close, iterations=2)
        mouth_bin = cv2.morphologyEx(mouth_bin, cv2.MORPH_OPEN, self._mouth_kernel_open, iterations=1)

        contours, _ = cv2.findContours(mouth_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask, best_cnt = self._merge_lip_contours(contours, lip_color_map, rh, rw)

        smile_curvature = 0.0
        mouth_width_ratio = 0.32
        mouth_height_ratio = 0.08
        mouth_openness = 0.15
        teeth_ratio = 0.0
        curve_pts: Optional[np.ndarray] = None

        if best_cnt is not None and clean_mask is not None:
            bx, by, bw, bh = cv2.boundingRect(best_cnt)
            mouth_width_ratio = float(bw) / float(self.CANON_W)
            mouth_height_ratio = float(bh) / float(self.CANON_H)

            mask_crop = clean_mask[by : by + bh, bx : bx + bw] > 0
            mouth_gray_crop = roi_gray[by : by + bh, bx : bx + bw]
            dark_thresh = max(35.0, cheek_gray * 0.52)
            dark_sq_ratio = float(np.count_nonzero((mouth_gray_crop < dark_thresh) & mask_crop)) / float(max(1, bw * bw))

            geom_open = float(bh) / float(max(1, bw))
            mid_x1 = int(bw * 0.30)
            mid_x2 = max(mid_x1 + 1, int(bw * 0.70))
            col_thickness = np.count_nonzero(mask_crop[:, mid_x1:mid_x2], axis=0)
            center_thickness = float(np.mean(col_thickness)) if col_thickness.size > 0 else float(bh)
            center_open_ratio = center_thickness / float(max(1, bw))

            mouth_openness = float(
                np.clip(0.50 * center_open_ratio + 0.25 * geom_open + 0.65 * dark_sq_ratio, 0.0, 1.5)
            )

            mouth_hsv_crop = roi_hsv[by : by + bh, bx : bx + bw]
            teeth_mask = (
                (mouth_hsv_crop[:, :, 2] > max(145, int(cheek_gray * 1.04)))
                & (mouth_hsv_crop[:, :, 1] < 65)
                & mask_crop
            )
            mask_area = max(1, int(np.count_nonzero(mask_crop)))
            teeth_ratio = float(np.count_nonzero(teeth_mask)) / float(mask_area)

            # --- Kurva Ganda (Centroid Mask + Celah Gelap Bibir) + Regresi Parabola Terbobot ---
            sub_mask = (clean_mask[:, bx : bx + bw] > 0).astype(np.float32)
            col_counts = np.sum(sub_mask, axis=0)
            valid_cols = col_counts > 0
            valid_idx = np.nonzero(valid_cols)[0]

            if valid_idx.size >= 8:
                # Pangkas 4% ujung terluar jika mulut lebar agar ekor morfologi 1px tidak mengganggu parabola
                if valid_idx.size >= 24:
                    trim = max(1, int(valid_idx.size * 0.04))
                    valid_idx = valid_idx[trim:-trim]

                xs_arr = (valid_idx + bx).astype(np.float32)
                sub_valid = sub_mask[:, valid_idx]
                counts_valid = col_counts[valid_idx]
                ys_cent = (np.sum(sub_valid * self._mouth_row_idx, axis=0) / counts_valid).astype(np.float32)

                # Padukan centroid mask dengan jalur celah bibir (commissure: gelap + tepi horizontal Sobel-Y)
                # Ambang 0.52 agar bibir manusia yang tebal (tertutup / sedikit terbuka) tetap terukur akurat
                if center_open_ratio < 0.52 and teeth_ratio < 0.16:
                    gray_cols = roi_gray[:, valid_idx + bx].astype(np.float32)
                    sy_cols = sobel_y_norm[:, valid_idx + bx].astype(np.float32)
                    dark_w = np.clip((cheek_gray - gray_cols) / max(35.0, cheek_gray * 0.50), 0.0, 1.0)
                    crevice_w = (0.65 * (dark_w ** 2) + 0.35 * sy_cols) * sub_valid
                    crevice_sum = np.sum(crevice_w, axis=0)
                    ys_crevice = np.where(
                        crevice_sum > 1e-3,
                        np.sum(crevice_w * self._mouth_row_idx, axis=0) / np.maximum(crevice_sum, 1e-3),
                        ys_cent,
                    ).astype(np.float32)
                    ys_crevice = _smooth_1d(ys_crevice, ksize=5)
                    ys_arr = _smooth_1d(0.55 * ys_cent + 0.45 * ys_crevice, ksize=3)
                else:
                    ys_arr = _smooth_1d(ys_cent, ksize=3)

                inv_bw = 1.0 / float(max(1, bw))
                u = (xs_arr - (bx + bw * 0.5)) * (2.0 * inv_bw)
                v = ys_arr * inv_bw
                w_col = np.sqrt(np.maximum(1.0, counts_valid)).astype(np.float64)

                # Regresi parabola kuadratik terbobot via normal equations 3x3
                u_f = u.astype(np.float64)
                v_f = v.astype(np.float64)
                u2 = u_f * u_f
                s0 = float(np.sum(w_col))
                s1 = float(np.sum(w_col * u_f))
                s2 = float(np.sum(w_col * u2))
                s3 = float(np.sum(w_col * u2 * u_f))
                s4 = float(np.sum(w_col * u2 * u2))
                A = np.array([[s4, s3, s2], [s3, s2, s1], [s2, s1, s0]], dtype=np.float64)
                rhs = np.array(
                    [float(np.sum(w_col * u2 * v_f)), float(np.sum(w_col * u_f * v_f)), float(np.sum(w_col * v_f))],
                    dtype=np.float64,
                )
                try:
                    coeffs = np.linalg.solve(A + np.eye(3) * 1e-6, rhs)
                except np.linalg.LinAlgError:
                    coeffs = np.array([0.0, 0.0, float(np.mean(v_f))])
                a_quad = float(coeffs[0])

                n_pts = len(ys_arr)
                edge_k = max(2, n_pts // 6)
                y_left = float(np.mean(ys_arr[:edge_k]))
                y_right = float(np.mean(ys_arr[-edge_k:]))
                mid_start = n_pts // 3
                mid_end = max(mid_start + 1, (2 * n_pts) // 3)
                y_mid = float(np.mean(ys_arr[mid_start:mid_end]))
                lift_l = (y_mid - y_left) * inv_bw
                lift_r = (y_mid - y_right) * inv_bw
                corner_lift = 0.5 * (lift_l + lift_r)
                # Redam artefak asimetris (bayangan samping / jenggot miring) jika sudut kiri & kanan berlawanan tajam
                if lift_l * lift_r < 0.0 and abs(lift_l - lift_r) > 0.08:
                    corner_lift *= 0.45

                open_damping = 1.0 if center_open_ratio < 0.68 else 0.60
                smile_curvature = float(np.clip((-0.65 * a_quad + 0.85 * corner_lift) * open_damping, -0.8, 0.8))

                if build_debug:
                    u_vis = np.linspace(-1.0, 1.0, 19)
                    v_vis = coeffs[0] * (u_vis ** 2) + coeffs[1] * u_vis + coeffs[2]
                    x_vis = u_vis * (bw * 0.5) + (bx + bw * 0.5)
                    y_vis = v_vis * float(max(1, bw))
                    curve_pts = np.stack([x_vis, y_vis], axis=1)

        mouth_vis: Optional[np.ndarray] = None
        if build_debug:
            mouth_vis = cv2.applyColorMap(map_u8, cv2.COLORMAP_INFERNO)
            if best_cnt is not None:
                cv2.drawContours(mouth_vis, [best_cnt], -1, (0, 255, 120), 1)
            if curve_pts is not None:
                cv2.polylines(mouth_vis, [curve_pts.astype(np.int32)], False, (0, 255, 255), 2)

        metrics = {
            "smile_curvature": smile_curvature,
            "mouth_width_ratio": mouth_width_ratio,
            "mouth_openness": mouth_openness,
            "mouth_height_ratio": mouth_height_ratio,
            "teeth_ratio": teeth_ratio,
        }
        return metrics, mouth_vis, curve_pts

    def _analyze_eyes_and_brows(
        self, face_gray: np.ndarray, build_debug: bool = True
    ) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        """Analisis zona mata, alis, dan glabella memakai Proyeksi Integral & Gradien Sobel."""
        src_gray = face_gray if build_debug else face_gray[:120, :]
        sobel_x = np.abs(cv2.Sobel(src_gray, cv2.CV_32F, 1, 0, ksize=3))
        sobel_y = np.abs(cv2.Sobel(src_gray, cv2.CV_32F, 0, 1, ksize=3))

        skin_ref = float(np.mean(face_gray[96:116, 40:120]))
        left_stats = self._measure_single_eye_brow(face_gray, sobel_y, x1=24, x2=74, is_left=True, skin_ref=skin_ref)
        right_stats = self._measure_single_eye_brow(face_gray, sobel_y, x1=86, x2=136, is_left=False, skin_ref=skin_ref)

        # Rata-rata berbobot kepercayaan alis kiri & kanan agar sisi yang terkena bayangan/poni tidak mendistorsi
        w_l = max(0.25, left_stats["brow_conf"])
        w_r = max(0.25, right_stats["brow_conf"])
        w_sum = w_l + w_r
        brow_eye_gap = (w_l * left_stats["gap"] + w_r * right_stats["gap"]) / w_sum
        brow_inner_drop = (w_l * left_stats["inner_drop"] + w_r * right_stats["inner_drop"]) / w_sum
        eye_openness = 0.5 * (left_stats["eye_open"] + right_stats["eye_open"])
        eye_confidence = min(left_stats["eye_conf"], right_stats["eye_conf"])

        brow_inner_y = int(round((w_l * left_stats["brow_y_inner"] + w_r * right_stats["brow_y_inner"]) / w_sum))
        gy1 = max(6, brow_inner_y - 10)
        gy2 = min(100, brow_inner_y + 12)
        sobel_x_smooth = cv2.GaussianBlur(sobel_x, (3, 3), 0)
        glabella_sx = float(np.mean(sobel_x_smooth[gy1:gy2, 74:86]))
        cheek_sx = (
            0.5 * (float(np.mean(sobel_x_smooth[96:116, 26:60])) + float(np.mean(sobel_x_smooth[96:116, 100:134])))
            + 18.0
        )
        glabella_furrow = float(np.clip(glabella_sx / cheek_sx, 0.0, 4.0))

        sobel_vis: Optional[np.ndarray] = None
        if build_debug:
            sobel_mag = sobel_x + sobel_y
            s_max = float(np.max(sobel_mag)) + 1e-5
            sobel_u8 = np.clip(sobel_mag * (255.0 / s_max), 0, 255).astype(np.uint8)
            sobel_vis = cv2.applyColorMap(sobel_u8, cv2.COLORMAP_TURBO)
            for stats, x1, x2 in ((left_stats, 24, 74), (right_stats, 86, 136)):
                by_outer = int(stats["brow_y_outer"])
                by_inner = int(stats["brow_y_inner"])
                ey = int(stats["eye_y"])
                if x1 == 24:
                    cv2.line(sobel_vis, (x1 + 4, by_outer), (x2 - 4, by_inner), (255, 255, 255), 2)
                else:
                    cv2.line(sobel_vis, (x1 + 4, by_inner), (x2 - 4, by_outer), (255, 255, 255), 2)
                cv2.line(sobel_vis, (x1 + 8, ey), (x2 - 8, ey), (0, 255, 255), 1)

        return {
            "brow_eye_gap": float(brow_eye_gap),
            "brow_inner_drop": float(brow_inner_drop),
            "eye_openness": float(eye_openness),
            "glabella_furrow": float(glabella_furrow),
            "left_eye_y": float(left_stats["eye_y"]),
            "right_eye_y": float(right_stats["eye_y"]),
            "eye_confidence": float(eye_confidence),
        }, sobel_vis

    def _measure_single_eye_brow(
        self,
        face_gray: np.ndarray,
        sobel_y: np.ndarray,
        x1: int,
        x2: int,
        is_left: bool,
        skin_ref: float,
    ) -> Dict[str, float]:
        """Mengukur posisi mata, ketinggian alis (jendela adaptif), kemiringan alis, dan keterbukaan mata."""
        eye_y1, eye_y2 = 44, 98
        eye_band_gray = face_gray[eye_y1:eye_y2, x1 + 6 : x2 - 6]
        eye_band_sy = sobel_y[eye_y1:eye_y2, x1 + 6 : x2 - 6]

        k25 = max(0, int(eye_band_gray.shape[1] * 0.25))
        q25 = np.partition(eye_band_gray, k25, axis=1)[:, k25].astype(np.float32)
        row_dark = np.clip(skin_ref - q25, 0.0, 255.0)
        row_edge = np.mean(eye_band_sy, axis=1)
        dark_max = float(np.max(row_dark))
        row_score = 0.55 * (row_dark / max(dark_max, 18.0)) + 0.45 * (row_edge / max(float(np.max(row_edge)), 10.0))
        row_score = _smooth_1d(row_score * self._eye_prior, ksize=3)
        eye_peak = int(np.argmax(row_score))
        e_lo = max(0, eye_peak - 2)
        e_hi = min(len(row_score), eye_peak + 3)
        e_w = np.maximum(0.0, row_score[e_lo:e_hi] - float(np.min(row_score[e_lo:e_hi])) + 1e-3)
        eye_y = float(eye_y1) + float(np.sum(np.arange(e_lo, e_hi, dtype=np.float32) * e_w) / np.sum(e_w))
        eye_conf = float(np.clip(dark_max / max(40.0, skin_ref * 0.45), 0.0, 1.0))

        eye_local_y1 = max(eye_y1 - 4, int(round(eye_y)) - 16)
        eye_local_y2 = min(eye_y2 + 4, int(round(eye_y)) + 17)
        eye_sy_patch = sobel_y[eye_local_y1:eye_local_y2, x1 + 8 : x2 - 8]
        lid_span = 12.0
        if eye_sy_patch.size > 0 and eye_sy_patch.shape[0] >= 6:
            sy_prof = np.mean(eye_sy_patch, axis=1)
            active_rows = np.nonzero(sy_prof > float(np.max(sy_prof)) * 0.35)[0]
            lid_span = float(active_rows[-1] - active_rows[0] + 1) if active_rows.size >= 2 else 8.0
            eye_open = float(np.clip(lid_span / float(max(1, eye_sy_patch.shape[1])), 0.08, 0.85))
        else:
            eye_open = 0.22

        # Jendela pencarian alis adaptif yang berjangkar anatomis di atas mata:
        # batas atas -44px mencegah detektor melompat ke garis rambut/bayangan dahi,
        # batas bawah berjarak aman di atas kelopak mata atas
        lid_clearance = max(12, int(lid_span * 0.58) + 4)
        brow_y1 = max(4, int(round(eye_y)) - 44)
        brow_y2 = max(brow_y1 + 10, int(round(eye_y)) - lid_clearance)
        half_w = (x2 - x1) // 2

        if is_left:
            outer_slice = (x1 + 3, x1 + half_w - 1)
            inner_slice = (x1 + half_w + 1, x2 - 3)
        else:
            inner_slice = (x1 + 3, x1 + half_w - 1)
            outer_slice = (x1 + half_w + 1, x2 - 3)

        def find_brow_y(sx1: int, sx2: int) -> Tuple[float, float]:
            patch_g = face_gray[brow_y1:brow_y2, sx1:sx2]
            patch_e = sobel_y[brow_y1:brow_y2, sx1:sx2]
            if patch_g.size == 0:
                return float((brow_y1 + brow_y2) * 0.5), 0.25
            k35 = max(0, int(patch_g.shape[1] * 0.35))
            q35 = np.partition(patch_g, k35, axis=1)[:, k35].astype(np.float32)
            dark_prof = np.clip(skin_ref - q35, 0.0, 255.0)
            edge_prof = np.mean(patch_e, axis=1)

            # Jika baris paling atas merupakan rambut/poni gelap yang menyambung dari tepi atas ROI,
            # abaikan pita rambut tersebut agar detektor tidak mengira garis rambut sebagai alis.
            start_row = 0
            hair_thresh = max(38.0, skin_ref * 0.32)
            if brow_y1 <= 10 and dark_prof.size > 10 and dark_prof[0] > hair_thresh:
                while start_row < dark_prof.size - 8 and dark_prof[start_row] > hair_thresh * 0.85:
                    start_row += 1

            sub_dark = _smooth_1d(dark_prof[start_row:], ksize=3)
            sub_edge = _smooth_1d(edge_prof[start_row:], ksize=3)
            max_d = float(np.max(sub_dark))
            max_e = float(np.max(sub_edge))
            # Lantai kontras (16.0 / 10.0) mencegah noise dahi datar diperbesar menjadi puncak palsu 1.0
            comb = 0.65 * (sub_dark / max(max_d, 16.0)) + 0.35 * (sub_edge / max(max_e, 10.0))

            # Prior Gaussian vertikal halus berpusat di posisi alis anatomis (eye_y - 26px)
            ys_abs = np.arange(brow_y1 + start_row, brow_y2, dtype=np.float32)
            brow_prior = 0.55 + 0.45 * np.exp(-((ys_abs - (eye_y - 26.0)) ** 2) / (2.0 * 13.0 ** 2))
            comb = comb * brow_prior

            peak = int(np.argmax(comb))
            lo = max(0, peak - 2)
            hi = min(len(comb), peak + 3)
            weights = np.maximum(0.0, comb[lo:hi] - float(np.min(comb[lo:hi])) + 1e-3)
            ys_idx = np.arange(lo, hi, dtype=np.float32)
            by_val = float(brow_y1 + start_row) + float(np.sum(ys_idx * weights) / np.sum(weights))
            b_conf = float(np.clip(max_d / max(32.0, skin_ref * 0.30), 0.15, 1.0))
            return by_val, b_conf

        brow_y_outer, conf_outer = find_brow_y(*outer_slice)
        brow_y_inner, conf_inner = find_brow_y(*inner_slice)
        brow_y_avg = 0.5 * (brow_y_outer + brow_y_inner)
        raw_drop = (brow_y_inner - brow_y_outer) / float(self.CANON_H)

        return {
            "eye_y": eye_y,
            "eye_conf": eye_conf,
            "brow_conf": float(min(conf_outer, conf_inner)),
            "brow_y_outer": brow_y_outer,
            "brow_y_inner": brow_y_inner,
            "gap": float(np.clip((eye_y - brow_y_avg) / float(self.CANON_H), 0.06, 0.32)),
            "inner_drop": float(np.clip(raw_drop, -0.085, 0.085)),
            "eye_open": float(eye_open),
        }
